"""Training-only prone/supine starts for Jump Mix."""
import torch
from .world_rng import uniform_batch


def encode_hips(queued, rising, params, degrees):
    """Encode only the delayed MIT setpoint in units of the original signed range."""
    hips = queued[:, 0::4]
    low, high = params[0, :2].unbind()
    scale = (degrees * 0.017453292519943295) / torch.where(hips < 0, -low, high)
    hips.copy_(torch.where(rising[:, None], hips * scale, hips))


def spawn(env, asset, ids, positions, orientations, velocity):
    from mjlab.utils.lab_api.math import quat_from_euler_xyz
    from .grounded_spawn import WheelKinematics

    mask = env.jump.rising[ids]
    limit = env.jump.get_up.get("hip_limit_deg")
    if limit is not None:
        ranges = env.sim.model.jnt_range
        for side in ("left", "right"):
            joint = env.sim.mj_model.joint(f"robot/{side}_hip_joint").id
            normal = positions.new_tensor(env.sim.mj_model.jnt_range[joint])
            wide = positions.new_tensor([-limit, limit]).deg2rad()
            ranges[ids, joint] = torch.where(mask[:, None], wide, normal)
    draws = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 8572, -1., 1., (4,))
    pitch = torch.where(draws[:, 0] < 0, -1., 1.) * (torch.pi / 2)
    if getattr(env.jump, "get_up_probe", False):
        # Forward is +X. Negative pitch puts the back of the torso down.
        pitch = torch.where(ids < 128, -torch.pi / 2, torch.pi / 2)
    q = quat_from_euler_xyz(torch.zeros_like(pitch), pitch, draws[:, 1] * torch.pi)
    if not hasattr(env, "steadybot_wheel_kinematics"):
        env.steadybot_wheel_kinematics = WheelKinematics(env.sim.mj_model, env.device)
    lowest = env.steadybot_wheel_kinematics.lowest_point(env.sim.data.qpos, ids, q)
    # Clear the folded knees and shell, then settle under gravity on the flat pad.
    z = (-lowest).clamp_min(.145) + .002
    start = env.scene.env_origins[ids] + torch.cat((draws[:, 2:] * 8, z[:, None]), 1)
    positions.copy_(torch.where(mask[:, None], start, positions))
    orientations.copy_(torch.where(mask[:, None], q, orientations))
    env.steadybot_episode_start_root_pos[ids] = positions
    env.land_region[ids] = torch.where(mask, 0, env.land_region[ids])
    env.push_schedule[ids, 0] = torch.where(mask, 100., env.push_schedule[ids, 0])
    asset.write_root_link_pose_to_sim(torch.cat((positions, orientations), 1), env_ids=ids)
    asset.write_root_link_velocity_to_sim(velocity.masked_fill(mask[:, None], 0.), env_ids=ids)


def score(j, grounded, gravity, both, dt):
    up = -gravity[:, 2]
    error = (j.actual - .2).abs()
    stable = (j.rising & ~grounded & both & (up > .99) & (error <= .015)
              & (j.xy_speed <= .1) & (j.yaw_rate.abs() <= .25) & (j.vz.abs() < .18))
    j.rise_hold = torch.where(stable, j.rise_hold + dt, 0.)
    success = j.rise_hold >= j.get_up["hold_s"] - 1e-5
    progress = up.clamp_min(0) + .4 * both * (1 - error / .1).relu()
    improvement = (progress - j.rise_best).relu()
    j.rise_best.copy_(torch.maximum(j.rise_best, progress))
    for key, value in j.terms.items():
        if key == "effort":
            continue
        rate = 0.
        if key == "level":
            rate = 4 * improvement / dt - .2 + 2 * stable
        elif key == "reach":
            rate = 8 * success / dt
        elif key == "failure":
            rate = -2 * (j.fall & ~success) / dt
        j.terms[key] = torch.where(j.rising, rate, value)
    return success
