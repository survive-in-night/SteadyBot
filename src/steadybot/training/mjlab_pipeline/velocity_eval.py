"""Paired first-episode stress tests, isolated from the training environment."""

import argparse
import json
from pathlib import Path
import torch

from .jump import actor_command
from .velocity import body_velocity


def trials(env, wrapper, policy, actor, obs):
    robot = env.scene["robot"]
    j = env.jump
    assert j.manual and j.guide.off
    device = env.device
    group = torch.arange(128, device=device) // 24
    group.clamp_max_(4)
    brake = group == 2
    low = group == 4
    friction = env.sim.model.geom_friction
    if friction.shape[0] != 128:
        raise RuntimeError("Low-friction trials require per-world friction")
    friction[low, :, 0] = 0.08
    force = torch.zeros(128, 1, 3, device=device)
    alive = torch.ones(128, dtype=torch.bool, device=device)
    rows = []
    for step in range(250):
        if step in (25, 125):
            j.xyz[:, 0] = 0.6 * ((group == 1) | low | (brake & (step < 125)))
        if step in (100, 105):
            force[group == 3, 0, 1] = 6.0 if step == 100 else 0.0
            robot.write_external_wrench_to_sim(
                force, torch.zeros_like(force), body_ids=[0]
            )
        obs["actor"][:, -3:] = actor_command(env)
        action = policy(obs)
        d = robot.data
        truth = body_velocity(d)
        speed = d.root_link_lin_vel_w[:, :2].norm(dim=1)
        tilt = torch.rad2deg((-d.projected_gravity_b[:, 2]).clamp(-1, 1).acos())
        yaw = d.heading_w
        target = j.xyz[:, 0, None] * torch.stack((yaw.cos(), yaw.sin()), 1)
        tracking = (d.root_link_lin_vel_w[:, :2] - target).norm(dim=1)
        values = [alive.float(), speed, tilt, tracking]
        if getattr(actor, "velocity_head", None) is not None:
            values.extend((actor.velocity_prediction - truth).unbind(1))
        rows.append(torch.stack(values, 1))
        obs, _, done, _ = wrapper.step(action)
        policy.reset(done.bool())
        alive &= ~done.flatten().bool()
    rows = torch.stack(rows).cpu()
    report = {}
    for i, name in enumerate(("stand", "drive", "brake", "push", "low_friction")):
        mask = (group == i).cpu()
        x = rows[:, mask]
        tail = x[(25, 25, 125, 100, 25)[i] :]
        samples = tail[tail[..., 0].bool()]
        stats = dict(
            starts=int(mask.sum()),
            survival=float(alive.cpu()[mask].float().mean()),
            balance_s=float(x[..., 0].sum(0).mean()) * env.step_dt,
            samples=len(samples),
        )
        if len(samples):
            stats.update(
                speed_m_s=float(samples[:, 1].mean()),
                tilt_deg=float(samples[:, 2].mean()),
                tracking_mae_m_s=float(samples[:, 3].mean()),
            )
            if samples.shape[-1] > 4:
                error = samples[:, 4:]
                stats.update(
                    mae_xyz=error.abs().mean(0).tolist(),
                    bias_xyz=error.mean(0).tolist(),
                    rmse_m_s=float(error.square().mean().sqrt()),
                )
        report[name] = stats
    return report


def main():
    from .jump_eval import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {
        str(p): evaluate(p.resolve(), velocity_trials=True) for p in args.checkpoints
    }
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
