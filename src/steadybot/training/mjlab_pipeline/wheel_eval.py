"""Matched first-episode wheel trials for Universal C ReachPoint."""
from .hardware import RADIUS
import hashlib
import json
from pathlib import Path

import torch


@torch.inference_mode()
def compare(wrapper, policy, env, limits):
    from .universal import ground
    j = env.jump
    assert j.skills.focus == "reach_terrain" and env.num_envs == 128
    j.skills.reach_level = len(j.mix.course["levels"]) - 1
    j.guide.off = True
    j.guide.fade = 0.
    env.wheel_benchmark = True
    motor = env.action_manager.get_term("torque")
    reports = []
    for limit in limits:
        motor.mit_params[2::4, 0] = -limit
        motor.mit_params[2::4, 1] = limit
        wrapper.seed(742)
        env.steadybot_episode_counters.zero_()
        env.instruments.last.fill_(-1)
        obs, _ = wrapper.reset()
        policy.reset()
        assert (j.task == 7).all()
        starts = torch.cat((env.sim.data.qpos.clone(), env.sim.data.qvel.clone(), j.mix.target), 1)
        digest = hashlib.sha256(starts.cpu().numpy().tobytes()).hexdigest()
        if reports:
            assert digest == reports[0]["starts"]
        alive = torch.ones(128, dtype=torch.bool, device=env.device)
        won, fell, uphill, downhill, cross = torch.zeros(5, 128, dtype=torch.bool, device=env.device)
        steps, peak, speed, sat, slip, supported, risk, catches, duration, wheel = torch.zeros(
            10, 128, device=env.device)
        prev = env.sim.data.geom_xpos[:, j.wheels].clone()
        for t in range(2252):
            obs, _, done, _ = wrapper.step(policy(obs))
            ended = done.flatten().bool()
            policy.reset(ended)
            won |= alive & j.mix.last_success
            fell |= alive & j.fall
            alive &= ~ended
            steps += alive
            pitch = torch.rad2deg(j.pitch_sine.clamp(-1, 1).asin())
            peak = torch.maximum(peak, pitch * alive)
            risk += alive & ((pitch > 12) | (risk > 0))
            caught = alive & (risk > 0) & (pitch < 5) & j.support.all(1)
            catches += caught
            duration += risk * caught
            risk.masked_fill_(caught, 0)
            speed += j.xy_speed * alive
            diag = motor.mit_diag[:, 2::4]
            sat += diag[:, :, 3].mean(1) * alive
            wheel += diag[:, :, 1].abs().mean(1) * alive
            pos = env.sim.data.geom_xpos[:, j.wheels]
            delta = pos - prev
            prev.copy_(pos)
            center = pos[:, :, :2].mean(1)
            heights = ground(env, center[:, None] + j.slope_offsets)
            gradient = (heights[:, :2] - heights[:, 2:]) / (2 * j.slope_offsets[0, 0])
            travel = torch.nn.functional.normalize(delta[:, :, :2].mean(1), dim=1)
            grade = (gradient * travel).sum(1)
            moving = alive & (j.xy_speed > .2) & j.support.all(1)
            uphill |= moving & (grade > .15)
            downhill |= moving & (grade < -.15)
            cross |= moving & ((gradient[:, 0]*travel[:, 1] - gradient[:, 1]*travel[:, 0]).abs() > .15)
            # Rolling mismatch proxy, using the axle perpendicular in the horizontal plane.
            yaw = env.scene["robot"].data.heading_w
            forward = torch.stack((yaw.cos(), yaw.sin()), 1)
            vx = (delta[:, :, :2] * forward[:, None]).sum(2) / env.step_dt
            rolling = vx.sign() * torch.hypot(vx, delta[:, :, 2] / env.step_dt)
            mask = j.support & alive[:, None]
            slip += ((rolling - RADIUS * diag[:, :, 1]).abs() * mask).sum(1)
            supported += mask.sum(1)
            if t % 100 == 99 and not alive.any():
                break
        assert not alive.any()
        report = dict(limit=limit, starts=digest, falls=int(fell.sum()), holds=int(won.sum()),
                      flat_falls=int(fell[:32].sum()), uphill=int(uphill.sum()),
                      downhill=int(downhill.sum()), cross=int(cross.sum()),
                      peak_deg=float(peak.max()), mean_peak_deg=float(peak.mean()),
                      recovery_s=float(duration.sum()*env.step_dt/catches.sum().clamp_min(1)),
                      recoveries=int(catches.sum()), unrecovered=int((risk>0).sum()),
                      speed=float(speed.sum()/steps.sum()), wheel_rad_s=float(wheel.sum()/steps.sum()),
                      torque_sat=float(sat.sum()/steps.sum()), slip_proxy=float(slip.sum()/supported.sum().clamp_min(1)))
        print(json.dumps(report), flush=True)
        reports.append(report)
    return reports


if __name__ == "__main__":
    import sys
    from .jump_eval import evaluate
    result = evaluate(Path(sys.argv[1]).resolve(), wheel_limits=[float(v) for v in sys.argv[3:]] or [18, 24, 28])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
