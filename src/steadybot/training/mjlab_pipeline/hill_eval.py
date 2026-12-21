"""Seeded, head-on 2 m terrain trials. Run with python -m ...hill_eval model.pt report.json."""

from .hardware import RADIUS
import itertools
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from . import jump_eval


def select_starts(grid, candidates, direction):
    """Select four groups of 32 on the actual heightfield, before fitting legs."""
    from .map_spawn import heights

    unit = direction[:, None]
    lateral = torch.stack((-unit[..., 1], unit[..., 0]), -1)

    def sample(x, y=0.0):
        return heights(grid, candidates + x * unit + y * lateral)

    base = sample(0)
    approach = (sample(0.3) - base).abs()
    crest = sample(0.8) - base
    end = sample(1.4) - base
    cross = (sample(0.7, 0.15) - sample(0.7, -0.15)).abs()
    rank = torch.stack(
        (
            candidates.abs().amax(2),
            approach + (crest - 0.07).abs() + end.abs() + cross,
            approach + (crest - 0.14).abs() + (end - 0.32).abs() + cross,
            approach + crest.abs() + end.abs() + (cross - 0.08).abs(),
        )
    )
    ids = torch.arange(len(candidates), device=grid.device)
    choice = rank[(ids % 128) // 32, ids].argmin(1)
    return candidates[ids, choice]


@torch.inference_mode()
def trial(wrapper, policy, env):
    from . import map_spawn
    from .universal import ground

    j = env.jump
    assert j.skills.focus == "reach_terrain"
    grid = list(itertools.product((1.1, .95, .75), (40., 100., 200.), (15., 10., 5.)))
    assert env.num_envs in (128, 512, 128 * len(grid))
    motor = env.action_manager.get_term("torque")
    sweep = env.num_envs > 128
    gains = (0, 1, 3, 5)
    if sweep:
        env.paired_trials = 128
    if env.num_envs == 128 * len(grid):
        import warp as wp
        assert (motor.wheel_pi[:, :, 3] == 5).all()
        gains = [f"{kd}/{slew:g}/{ms:g}" for kd, slew, ms in grid]
        base = motor.mit_params.cpu().tolist()
        params = motor.wheel_pi.new_tensor([
            [kd, base[0][2], base[0][3], base[3][2], slew, ms / 1000]
            for kd, slew, ms in grid
        ]).repeat_interleave(128, 0)
        motor.mit_trials = wp.from_torch(params)
    elif sweep:
        motor.wheel_pi[:, :, 3] = motor.wheel_pi.new_tensor(gains).repeat_interleave(
            128
        )[:, None]
    j.guide.off = True
    j.guide.fade = 0.0
    env.ppo_updates = max(500, j.cfg["universal"].get("map_spawn", {}).get("flat_until", 0))
    j.mix.course["levels"] = [[2.0, 2.0, 0.0]] * len(j.mix.course["levels"])
    wrapper.seed(742)
    env.steadybot_episode_counters.zero_()
    env.instruments.last.fill_(-1)
    original = map_spawn.spawn_map

    def spawn(e, ids, positions, orientations, cfg):
        # The sampler normally looks along a random bearing. Override just
        # that sample for terrain selection, matching the head-on command.
        draw = map_spawn.uniform_batch

        def fixed(*args):
            result = draw(*args)
            if args[3] == 8621:
                result[:, 2] = 0.5
            return result

        with patch.object(map_spawn, "uniform_batch", fixed):
            original(
                e,
                ids,
                positions,
                orientations,
                {**cfg, "map_spawn": {"uphill_fraction": 1.0}},
            )

    with (
        patch.object(map_spawn, "approach", select_starts),
        patch.object(map_spawn, "spawn_map", spawn),
    ):
        obs, _ = wrapper.reset()
    policy.reset()
    assert (j.task == 7).all()
    start = torch.cat(
        [
            env.sim.data.qpos.clone(),
            env.sim.data.qvel.clone(),
            j.mix.target,
            env.push_schedule,
        ],
        1,
    )
    origin = start[:, :2]
    route = j.mix.target - origin
    assert torch.allclose(route.norm(dim=1), torch.full_like(j.age, 2.0), atol=1e-4)
    unit = torch.nn.functional.normalize(route, dim=1)
    if sweep:
        from .mit_eval import check_pairs

        check_pairs(start, "starts and targets")
        check_pairs(obs["actor"], "initial sensors")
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
    alive = torch.ones_like(j.age, dtype=torch.bool)
    prev = env.sim.data.geom_xpos[:, j.wheels].clone()
    peak = torch.zeros_like(j.age)
    falls, holds = alive.clone().zero_(), alive.clone().zero_()
    stats = []
    for _ in range(2252):
        obs, _, done, _ = wrapper.step(policy(obs))
        ended = done.flatten().bool()
        policy.reset(ended)
        falls |= alive & j.fall
        holds |= alive & j.mix.last_success
        alive &= ~ended
        wheels = env.sim.data.geom_xpos[:, j.wheels]
        delta = (wheels - prev) / env.step_dt
        prev.copy_(wheels)
        along = ((wheels[:, :, :2].mean(1) - origin) * unit).sum(1)
        peak = torch.maximum(peak, along.masked_fill(~alive, 0.0))
        diag = motor.mit_diag[:, 2::4]
        speed = (delta[:, :, :2].mean(1) * unit).sum(1)
        stalled = (speed.abs() < 0.05) & (j.mix.distance > 0.7)
        slip = (RADIUS * diag[:, :, 1].abs() - delta.norm(dim=2) > 0.18) & j.support
        gravity = env.scene["robot"].data.projected_gravity_b
        stats.append(
            torch.stack(
                [
                    speed,
                    stalled,
                    diag[:, :, 0].abs().mean(1),
                    motor._delivered_torque[:, 2::4].abs().mean(1),
                    diag[:, :, 3].mean(1),
                    slip.float().mean(1),
                    j.support.all(1),
                    torch.rad2deg(torch.atan2(gravity[:, 1], -gravity[:, 2])).abs(),
                    torch.rad2deg(j.pitch_sine.clamp(-1, 1).asin()).abs(),
                    speed <= -0.05,
                    (j.mix.distance <= j.mix.radius),
                ],
                1,
            ).masked_fill(~alive[:, None], torch.nan)
        )
        if len(stats) % 100 == 0:
            remaining = int(alive.sum())
            print(f"[Hills] step {len(stats)}: {remaining} active", flush=True)
            if not remaining:
                break
    data = torch.stack(stats).cpu()
    rise = ground(env, origin + 0.8 * unit) - ground(env, origin)
    if sweep:
        reports = {}
        for i, gain in enumerate(gains):
            ids = slice(i * 128, (i + 1) * 128)
            reports[gain] = summarize(
                start[ids], data[:, ids], rise[ids], peak[ids], falls[ids], holds[ids]
            )
            section = data[:, ids]
            seconds = (section[:, :, 0].isfinite().sum(0) + 1).clamp_max(len(data)) * env.step_dt
            reports[gain]["total"] = dict(
                mean_s=float(seconds.mean()), seconds=seconds.tolist(),
                survived_1s=int((seconds >= 1).sum()), survived_5s=int((seconds >= 5).sum()),
                rollback=float(section[:, :, 9].nanmean()),
                mean_peak_m=float(peak[ids].mean()),
                net_m_s=float(section[:, :, 0].nanmean()),
                falls=int(falls[ids].sum()), held=int(holds[ids].sum()),
            )
        return reports
    return summarize(start, data, rise, peak, falls, holds)


def summarize(start, data, rise, peak, falls, holds):
    report = dict(starts=hashlib.sha256(start.cpu().numpy().tobytes()).hexdigest())
    for i, label in enumerate(("flat", "bump", "uphill", "cross")):
        group = slice(i * 32, (i + 1) * 32)
        rows = data[:, group]
        stalled = rows[rows[:, :, 1] == 1]
        means = stalled.mean(0).tolist() if len(stalled) else [None] * 9
        report[label] = dict(
            rise_m=float(rise[group].mean()),
            rollback=float(rows[:, :, 9].nanmean()),
            entered=int((rows[:, :, 10] == 1).any(0).sum()),
            mean_peak_m=float(peak[group].mean()),
            passed_1_4m=int((peak[group] >= 1.4).sum()),
            falls=int(falls[group].sum()),
            held=int(holds[group].sum()),
            speed=float(rows[:, :, 0].nanmean()),
            slow_fraction=float(rows[:, :, 1].nanmean()),
            roll_deg=float(rows[:, :, 7].nanmean()),
            pitch_deg=float(rows[:, :, 8].nanmean()),
            slow_command_rad_s=means[2],
            slow_torque_nm=means[3],
            slow_limited=means[4],
            slow_slip=means[5],
            slow_both=means[6],
        )
    return report


if __name__ == "__main__":
    result = jump_eval.evaluate(
        Path(sys.argv[1]).resolve(), terrain_trials="drive" if "--drive" in sys.argv else ("ki" if "--ki" in sys.argv else True)
    )
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False))
