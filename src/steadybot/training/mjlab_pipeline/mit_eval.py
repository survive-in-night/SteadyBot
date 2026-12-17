"""Compare Universal C ground controllers on paired first episodes, without PPO."""

import hashlib
from functools import wraps
import itertools
import json
from pathlib import Path
import sys

import torch

N = 128
BASE = (0.45, 12.0, 0.4, 8.0, 20.0)


def grid():
    return [
        (kd, kp, damp, roll, slew)
        for kd, (kp, damp), roll, slew in itertools.product(
            (0.45, 0.55, 0.65),
            ((12.0, 0.4), (15.0, 0.5), (18.0, 0.6)),
            (8.0, 10.0, 12.0),
            (20.0, 30.0, 40.0),
        )
    ]


def choose(reports):
    """Keep hold rate within 2 percentage points of stock, then minimize falls."""
    baseline = reports[0]
    if tuple(baseline["params"]) != BASE or any(
        r["starts"] != baseline["starts"] for r in reports
    ):
        raise ValueError("Missing baseline or unmatched starts")
    return min(
        (r for r in reports if r["holds"] >= baseline["holds"] - 0.02 * N),
        key=lambda r: (
            r["falls"],
            -r["holds"],
            r["peak_pitch"],
            r["wheel_limit"],
            r["params"],
        ),
    )


def check_pairs(tensor, name):
    groups = tensor.reshape(-1, N, *tensor.shape[1:])
    if not torch.equal(groups, groups[:1].expand_as(groups)):
        raise ValueError(
            f"{name} differs between controllers, max delta "
            f"{(groups.float() - groups[:1].float()).abs().max().item()}"
        )
    return groups[0]


def pair_randomization(func):
    """Share the initial hardware draw before mjlab recomputes model constants."""

    @wraps(func)
    def reset(env, env_ids, **kwargs):
        func(env, env_ids, **kwargs)
        if not getattr(env, "paired_trials", 0) or (
            env_ids is not None and len(env_ids) != env.num_envs
        ):
            return
        fields = getattr(func, "model_fields", ())
        tensors = [getattr(env.sim.model, key) for key in fields]
        if func.__name__ == "encoder_bias":
            tensors.append(env.scene["robot"].data.encoder_bias)
        for tensor in tensors:
            if tensor.shape[0] == env.num_envs:
                tensor[N:] = (
                    tensor[:N]
                    .clone()
                    .repeat(env.num_envs // N - 1, *([1] * (tensor.ndim - 1)))
                )

    return reset


@torch.inference_mode()
def compare(wrapper, policy, env, trials):
    import warp as wp

    j, n = env.jump, env.num_envs
    if j.skills.focus != "reach_terrain" or n != N * len(trials):
        raise ValueError("Expected 128 ReachPoint Terrain worlds per controller")
    j.skills.reach_level = len(j.mix.course["levels"]) - 1
    j.guide.off, j.guide.fade = True, 0.0
    env.wheel_benchmark, env.paired_trials = True, N
    motor = env.action_manager.get_term("torque")
    params = torch.tensor(
        trials, dtype=torch.float32, device=env.device
    ).repeat_interleave(N, 0)
    motor.mit_trials = wp.from_torch(params)
    wrapper.seed(742)
    env.steadybot_episode_counters.zero_()
    env.instruments.last.fill_(-1)
    obs, _ = wrapper.reset()
    policy.reset()
    assert (j.task == 7).all()
    starts = check_pairs(
        torch.cat(
            (env.sim.data.qpos.clone(), env.sim.data.qvel.clone(), j.mix.target), 1
        ),
        "starts",
    )
    digest = hashlib.sha256(starts.cpu().numpy().tobytes()).hexdigest()
    for key in (
        "body_mass",
        "body_ipos",
        "body_inertia",
        "body_iquat",
        "dof_damping",
        "geom_friction",
    ):
        check_pairs(getattr(env.sim.model, key).clone(), key)
    check_pairs(env.scene["robot"].data.encoder_bias, "encoder bias")
    for name in (
        "mit_gains",
        "strength_scale",
        "battery_scale",
        "response_time_scale",
        "dead_zone",
        "thermal_scale",
        "delay_jitter_steps",
    ):
        check_pairs(getattr(motor, name), name)
    check_pairs(obs["actor"], "initial sensors")
    print("Paired starts", digest, flush=True)
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    won, fell = torch.zeros(2, n, dtype=torch.bool, device=env.device)
    steps, peak, wheel_sat, leg_sat, speed, wheel_err, lost = torch.zeros(
        7, n, device=env.device
    )
    for t in range(2252):
        obs, _, done, _ = wrapper.step(policy(obs))
        ended = done.flatten().bool()
        policy.reset(ended)
        won |= alive & j.mix.last_success
        fell |= alive & j.fall
        alive &= ~ended
        steps += alive
        peak = torch.maximum(peak, j.pitch_sine * alive)
        speed += j.xy_speed * alive
        lost += alive & ~j.support.all(1)
        diag = motor.mit_diag
        wheels = diag[:, 2::4]
        wheel_sat += wheels[:, :, 3].mean(1) * alive
        leg_sat += diag[:, [0, 1, 3, 4, 5, 7], 3].mean(1) * alive
        wheel_err += (wheels[:, :, 0] - wheels[:, :, 1]).abs().mean(1) * alive
        if t % 250 == 249:
            print("step", t + 1, "active", int(alive.sum()), flush=True)
            if not alive.any():
                break
    assert not alive.any()
    peak = torch.rad2deg(peak.clamp(-1, 1).asin())
    results = []
    for i, row in enumerate(trials):
        sl = slice(i * N, (i + 1) * N)

        def mean(x):
            return float(x[sl].sum() / steps[sl].sum().clamp_min(1))

        results.append(
            dict(
                params=row,
                starts=digest,
                holds=int(won[sl].sum()),
                falls=int(fell[sl].sum()),
                flat_falls=int(fell[i * N : i * N + 32].sum()),
                peak_pitch=float(peak[sl].mean()),
                speed=mean(speed),
                wheel_limit=mean(wheel_sat),
                leg_limit=mean(leg_sat),
                wheel_mae=mean(wheel_err),
                missing_support=mean(lost),
                outcomes="".join(
                    "H" if h else "F" if f else "-"
                    for h, f in zip(won[sl].tolist(), fell[sl].tolist())
                ),
            )
        )
    return results


if __name__ == "__main__":
    from .jump_eval import evaluate

    reports = evaluate(Path(sys.argv[1]).resolve(), mit_trials=grid())
    Path(sys.argv[2]).write_text(json.dumps(reports, indent=2))
    print("Best", choose(reports))
