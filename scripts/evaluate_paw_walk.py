"""Compare flat-floor Walk controllers on 128 fixed CPU starts at 0.12 and 0.22 m/s."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from steadybot.training.mjlab_pipeline.paw_env import PawEnv, profile, route_coordinates, speed_assist
from steadybot.training.mjlab_pipeline.paw_model import PAW_CONFIG
from steadybot.training.mjlab_pipeline.paw_ppo import make_ppo


STARTS, STEPS, HZ = 128, 500, 50
SPEEDS = (.12, .22)
SEED = 42
STEP_SEED = 2026
FIELDS = ("fall", "vx", "x", "y", "yaw", "tilt", "rocking")
WALK_SPEED_RATIO, WALK_STEPS_S = .5, 2.


def _reset(env):
    # Compare one assistance level across every world, including direct callers.
    env.minimal_worlds.zero_()
    if env.slow_cfg:
        # Preserve the fixed commands and original random draws used by old traces.
        env.slow_cfg = dict(env.slow_cfg, fraction=0.)
    torch.manual_seed(SEED)
    env._reset(env.env_ids)
    env.sim.forward()
    env._state()
    env.last_xy.copy_(env.positions[:, :, :2])
    env.last_axes.copy_(env.pad_rotations[..., :2, :])
    env.speed_cap = SPEEDS[1]
    # Walk samples the upper half of the speed interval after the command ramp.
    env.walk_draw[::2] = SPEEDS[0] / (SPEEDS[1] / 2) - 1
    env.walk_draw[1::2] = 1.
    obs = env.observations()
    initial = torch.cat((env.qpos, env.qvel, env.gains, env.bias,
                         env.walk_draw[:, None], env.radar_draw[:, None]), 1)
    return obs, initial.numpy()


def _baseline(path, initial):
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(initial, archive["initial"]):
            raise ValueError("The baseline has different initial states, gains, biases or task draws")
        data = {field: archive[field] for field in FIELDS}
        # Older traces have no contact history from which to recover cadence.
        if "step_count" in archive:
            data["step_count"] = archive["step_count"]
    if any(v.shape != (STEPS, len(initial)) for v in data.values()):
        raise ValueError("Expected one baseline sample per world and control step")
    return data


@torch.inference_mode()
def trial(env, actor, baseline=None):
    if not np.isclose(env.step_dt, 1 / HZ):
        raise ValueError("The paired test requires 50 Hz control")
    obs, initial = _reset(env)
    previous = _baseline(baseline, initial) if baseline else None
    actor.reset()
    # Read the last pose before a timeout can replace it with a new start.
    env.episode_steps = STEPS + 1
    data = {k: np.empty((STEPS, env.num_envs), dtype=bool if k == "fall" else np.float32)
            for k in FIELDS}
    data["step_count"] = np.empty((STEPS, env.num_envs), dtype=np.int32)
    for t in range(STEPS):
        raw = actor(obs)
        torch.manual_seed(STEP_SEED + t)
        obs, _, done, _ = env.step(raw)
        actor.reset(done)
        rotation = env.R
        data["fall"][t] = done.numpy()
        data["step_count"][t] = env.step_count.numpy()
        # Report route-relative axes even for randomized headings.
        xy = route_coordinates(env.qpos[:, :2], env.route)
        data["vx"][t] = (env.qvel[:, :2] * env.route).sum(1).numpy()
        data["x"][t] = xy[:, 0].numpy()
        data["y"][t] = xy[:, 1].numpy()
        data["yaw"][t] = torch.rad2deg(torch.atan2(env.route_heading[:, 1], env.route_heading[:, 0])).numpy()
        data["tilt"][t] = torch.rad2deg(torch.acos(rotation[:, 2, 2].clamp(-1, 1))).numpy()
        data["rocking"][t] = torch.linalg.norm(env.qvel[:, 3:5], dim=1).numpy()
    return dict(initial=initial, **data), previous


def _metrics(data, mask):
    if not mask.any():
        return None
    # Match each surviving world to its own command even in the combined row.
    targets = np.asarray(SPEEDS, dtype=data["vx"].dtype)[np.flatnonzero(mask) % 2]
    speed = data["vx"][HZ:, mask].mean(axis=0, dtype=np.float64)
    metrics = dict(
        speed_x_after_1s_m_s=float(data["vx"][HZ:, mask].mean()),
        mean_absolute_speed_error_m_s=float(np.abs(speed - targets).mean()),
        mean_final_x_m=float(data["x"][-1, mask].mean()),
        median_final_x_m=float(np.median(data["x"][-1, mask])),
        mean_absolute_y_m=float(np.abs(data["y"][:, mask]).mean()),
        mean_signed_final_y_m=float(data["y"][-1, mask].mean()),
        mean_absolute_final_y_m=float(np.abs(data["y"][-1, mask]).mean()),
        mean_absolute_final_yaw_deg=float(np.abs(data["yaw"][-1, mask]).mean()),
        rms_body_tilt_deg=float(np.sqrt(np.square(data["tilt"][:, mask]).mean())),
        rms_body_rock_rad_s=float(np.sqrt(np.square(data["rocking"][:, mask]).mean())),
    )
    if "step_count" in data:
        # The cumulative alternating-landing counter resets on done. Only
        # survivors enter this calculation, over the same interval as speed.
        counts = data["step_count"]
        cadence = (counts[-1, mask] - counts[HZ - 1, mask]) / ((STEPS - HZ) / HZ)
        walking = (speed >= WALK_SPEED_RATIO * targets) & (cadence >= WALK_STEPS_S)
        metrics.update(steps_s=float(cadence.mean()), walking_count=int(walking.sum()))
    return metrics


def summarize(data, previous=None):
    alive = ~data["fall"].any(0)
    ids = np.arange(len(alive))
    rows = []
    for i, speed in enumerate((*SPEEDS, "both")):
        selected = ids % 2 == i if speed != "both" else np.ones_like(alive)
        survived = selected & alive
        row = dict(command_m_s=speed, starts=int(selected.sum()), survived=int(survived.sum()),
                   survivors=_metrics(data, survived))
        if previous is not None:
            before = selected & ~previous["fall"].any(0)
            common = survived & before
            row.update(baseline_survived=int(before.sum()), paired_survived=int(common.sum()),
                       paired_baseline=_metrics(previous, common), paired_current=_metrics(data, common))
        rows.append(row)
    return rows


def evaluate(checkpoint, *, paws=PAW_CONFIG, stiffness=None, damping=None, baseline=None, trace=None,
             random_course=False, assistance=None):
    torch.set_num_threads(1)
    cfg = profile()
    cfg.update(num_envs=STARTS, steps=4, minibatches=1)
    cfg["curriculum"]["stand_fraction"] = 0.
    cfg["curriculum"]["random_course"] = random_course
    cfg["residual"]["minimal_fraction"] = 0.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("profile") != "spring-paws":
        raise ValueError("A spring-paws checkpoint is required")
    # Old checkpoints had no speed-dependent cap. An explicit override is
    # always literal, even for checkpoints trained with limited assistance.
    cfg["curriculum"]["slow_walk"] = (state["config"]["curriculum"].get("slow_walk")
                                      if assistance is None else None)
    model = json.loads(paws.read_text(encoding="utf-8"))
    if stiffness is not None:
        model["toe"]["stiffness_nm_rad"] = stiffness
    if damping is not None:
        model["toe"]["damping_nms_rad"] = damping
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paws.json"
        path.write_text(json.dumps(model), encoding="utf-8")
        env = PawEnv(cfg, "cpu", state["iter"], paws_config=path)
    if assistance is None:
        # Older paw checkpoints used a fixed reference for every update.
        assistance = state.get("assistance")
        if assistance is None and "fade" not in state["config"]["residual"]:
            assistance = state["config"]["residual"]["reference_weight"]
    env.set_iteration(state["iter"], assistance=assistance)
    if env.stage != "Walk":
        raise ValueError("Choose a checkpoint from Walk")
    algo = make_ppo(env, env.observations(), cfg)
    algo.load(state)
    data, previous = trial(env, algo.actor.eval(), baseline)
    if trace:
        np.savez(trace, **data)
    weights = torch.full((len(SPEEDS),), env.assistance)
    if env.slow_cfg:
        weights = speed_assist(torch.tensor(SPEEDS), env.assistance, env.slow_cfg)
    return dict(checkpoint=str(checkpoint), baseline=str(baseline) if baseline else None,
                seed=SEED, step_seed=STEP_SEED, duration_s=STEPS / HZ, toe=model["toe"],
                walking_criteria=dict(after_s=1., min_speed_ratio=WALK_SPEED_RATIO, min_steps_s=WALK_STEPS_S),
                residual=cfg["residual"], assistance=env.assistance, random_course=random_course,
                assistance_by_speed=dict(zip(SPEEDS, weights.tolist(), strict=True)),
                results=summarize(data, previous))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--paws", type=Path, default=PAW_CONFIG)
    parser.add_argument("--stiffness", type=float, help="Toe spring stiffness in Nm/rad")
    parser.add_argument("--damping", type=float, help="Toe damping in Nm s/rad")
    parser.add_argument("--baseline", type=Path, help="Verify starts and compare against an earlier NPZ trace")
    parser.add_argument("--trace", type=Path, help="Save an NPZ trace for future comparisons")
    parser.add_argument("--random-course", action="store_true", help="Rotate each start and measure along its route")
    parser.add_argument("--assistance", type=float, help="Override the saved reference weight (0 to 1)")
    parser.add_argument("--output", type=Path, help="Write the JSON summary")
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = json.dumps(evaluate(**args), indent=2, allow_nan=False)
    if output:
        output.write_text(report, encoding="utf-8")
    print(report)
