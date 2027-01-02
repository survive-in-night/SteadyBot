"""Paired flat-floor evaluation of a paw checkpoint with and without its gait."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from steadybot.training.mjlab_pipeline.paw_env import PawEnv, profile
from steadybot.training.mjlab_pipeline.paw_ppo import make_ppo


@torch.inference_mode()
def trial(env, actor, mode, seed, first_imu=None):
    torch.manual_seed(seed)
    env.cfg["residual"]["enabled"] = mode != "policy"
    env._reset(env.env_ids)
    env.sim.forward()
    env._state()
    env.last_xy.copy_(env.positions[:, :, :2])
    env.last_axes.copy_(env.pad_rotations[..., :2, :])
    obs = env.observations()
    # The parallel contact solver can sum the initial forces in a different
    # order. Replay the first sensor packet across all three controllers.
    if first_imu is not None:
        torch.testing.assert_close(obs["actor"][:, :6], first_imu, atol=.001, rtol=0)
        for key in ("actor", "critic"):
            obs[key][:, :6] = first_imu
    initial = torch.cat((env.qpos, env.qvel, env.gains, env.walk_draw[:, None],
                         env.radar_draw[:, None], obs["actor"]), dim=1).clone()
    actor.reset()
    alive = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    totals = torch.zeros(env.num_envs, 8, device=env.device)
    final = torch.zeros(env.num_envs, 2, device=env.device)
    # Read the final pose at the time limit before the automatic timeout reset.
    steps = env.episode_steps
    env.episode_steps += 1
    try:
        for _ in range(steps):
            raw = actor(obs) if mode != "gait" else torch.zeros_like(env.previous)
            obs, reward, done, extras = env.step(raw)
            actor.reset(done)
            alive &= ~done
            values = torch.stack((env.command_used[:, 0], env.horizontal[:, 0], env.support.sum(1) == 1,
                                  env.qvel[:, 3:5].square().sum(1), env.pad_speeds.mean(1), reward,
                                  env.oscillation.square().mean(1), torch.ones_like(reward)), 1)
            totals += torch.where(alive[:, None], values, 0.)
            final = torch.where(alive[:, None], torch.stack((env.qpos[:, 0], env.step_count), 1), final)
    finally:
        env.episode_steps = steps
    count = totals[:, -1].clamp(min=1)
    summary = totals.sum(0) / count.sum()
    return initial, dict(mode=mode, starts=env.num_envs, duration_s=steps * env.step_dt,
                         survived=int(alive.sum()), mean_speed=float(summary[1]), mean_command=float(summary[0]),
                         median_x_m=float(final[:, 0].median()), median_speed=float((totals[:, 1] / count).median()),
                         steps_s=float(final[:, 1].sum() / count.sum() / env.step_dt),
                         single_support=float(summary[2]), rock_rms=float(summary[3].sqrt()),
                         slip_m_s=float(summary[4]), mean_reward=float(summary[5]),
                         action_d2_rms=float(summary[6].sqrt()))


def evaluate(path, device, starts):
    cfg = profile()
    cfg["residual"]["minimal_fraction"] = 0.
    # Keep the original speed draws and full authority in the gait-only trial.
    cfg["curriculum"].pop("slow_walk", None)
    cfg.update(num_envs=starts, steps=4, minibatches=1)
    cfg["curriculum"]["stand_fraction"] = 0.
    cfg["curriculum"]["random_course"] = False  # match historical +X starts
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("profile") != "spring-paws":
        raise ValueError("A spring-paws checkpoint is required")
    env = PawEnv(cfg, device, state["iter"])
    if env.stage != "Walk":
        raise ValueError("Choose a checkpoint from Walk")
    algo = make_ppo(env, env.observations(), cfg)
    algo.load(state)
    algo.actor.eval()
    previous = first_imu = None
    results = []
    for mode in ("policy", "gait", "residual"):
        weight = state.get("assistance")
        if weight is None:
            weight = state["config"]["residual"]["reference_weight"]
        env.set_iteration(state["iter"], assistance=weight if mode == "residual" else 1.)
        initial, row = trial(env, algo.actor, mode, cfg["seed"], first_imu)
        first_imu = initial[:, -30:-24]
        if previous is not None:
            torch.testing.assert_close(initial, previous, rtol=0, atol=0)
        previous = initial
        results.append(row)
        print(json.dumps(row), flush=True)
    return dict(checkpoint=str(path), seed=cfg["seed"], speed_cap=env.speed_cap, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--starts", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with (nullcontext() if args.device == "cpu" else torch.cuda.stream(torch.cuda.Stream(device=args.device))):
        report = evaluate(args.checkpoint, args.device, args.starts)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
