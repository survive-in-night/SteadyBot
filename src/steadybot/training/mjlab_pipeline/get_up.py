"""Training-only prone/supine starts for Jump Mix."""
import torch
from .world_rng import uniform_batch


def encode_hips(queued, rising, params, degrees):
    """Encode only the delayed MIT setpoint in units of the original signed range."""
    hips = queued[:, 0::4]
    low, high = params[0, :2].unbind()
    scale = (degrees * 0.017453292519943295) / torch.where(hips < 0, -low, high)
    hips.copy_(torch.where(rising[:, None], hips * scale, hips))


def select_floor(env, ids, rising):
    # A flat box face against heightfield triangles can yield a false EPA
    # penetration as deep as the entire chassis. Use analytic plane contacts
    # on the flat recovery pad and never leave two active surfaces.
    model = env.sim.mj_model
    terrain = model.geom("task_objects/dsl_jump_floor").id
    plane = model.geom("task_objects/dsl_recovery_floor").id
    fields = env.sim.model
    fields.geom_pos[ids, terrain, 2] = torch.where(rising, -32., 0.)
    fields.geom_pos[ids, plane, 2] = torch.where(rising, 0., -32.)
    fields.geom_friction[ids, plane] = fields.geom_friction[ids, terrain]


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
    env.jump.rise_side[ids] = -pitch.sign()
    q = quat_from_euler_xyz(torch.zeros_like(pitch), pitch, draws[:, 1] * torch.pi)
    if not hasattr(env, "steadybot_wheel_kinematics"):
        env.steadybot_wheel_kinematics = WheelKinematics(env.sim.mj_model, env.device)
    model = env.sim.mj_model
    select_floor(env, ids, mask)
    radius = float(model.geom("robot/left_upper_link_geom").size[0])
    lowest = env.steadybot_wheel_kinematics.recovery_floor(env.sim.data.qpos, ids, q, radius)
    # At exactly +/-90 degrees the chassis X axis is vertical. Avoid dropping
    # a flat face several centimetres onto the height field on every reset.
    shell = model.geom("robot/base_collision")
    depth = float(shell.size[0]) - env.jump.rise_side[ids] * float(shell.pos[0])
    z = torch.maximum(-lowest, depth) + .002
    start = env.scene.env_origins[ids] + torch.cat((draws[:, 2:] * 8, z[:, None]), 1)
    positions.copy_(torch.where(mask[:, None], start, positions))
    orientations.copy_(torch.where(mask[:, None], q, orientations))
    env.steadybot_episode_start_root_pos[ids] = positions
    env.land_region[ids] = torch.where(mask, 0, env.land_region[ids])
    env.push_schedule[ids, 0] = torch.where(mask, 100., env.push_schedule[ids, 0])
    asset.write_root_link_pose_to_sim(torch.cat((positions, orientations), 1), env_ids=ids)
    asset.write_root_link_velocity_to_sim(velocity.masked_fill(mask[:, None], 0.), env_ids=ids)


PHASES = ("lower", "support", "lift", "balance")


def phased_rise(j, guide, action, solo):
    robot = j.rise_robot
    gravity = robot.projected_gravity_b
    both = j.support.all(1)
    contact = j.support.any(1)
    # Hysteresis keeps a brief loss of support from restarting a good sweep.
    upright = (j.rise_up > .72) & both & (j.rise_clear > 0)
    balancing = (j.rise_phase == 3) & (j.rise_up > .60) & contact & (j.rise_clear > 0)
    catch = j.rising & (upright | balancing)
    elapsed = j.age - j.rise_start
    sweep_age = elapsed - 1.55 * (j.rise_side > 0)
    lifting = j.rise_lift > 0
    j.rise_last_support.copy_(torch.where(contact, j.age, j.rise_last_support))
    lost = (j.age - j.rise_last_support > .40) & ~contact & (j.rise_up < .4)
    failed_lift = lifting & (((j.age - j.rise_lift > 1.05) & (j.rise_up < .60)) | lost | (j.age - j.rise_lift > 1.6))
    retry = j.rising & ~catch & (
        ((j.rise_phase == 3) & (j.rise_up < .40)) | failed_lift | (~lifting & (sweep_age > 1.24)))
    # Reclassify on every retry. A lateral fall uses the longer roll-over
    # sweep, alternating direction if the body remains on its side.
    lateral = gravity[:, 1].abs() > gravity[:, 0].abs()
    side = torch.where(lateral, -j.rise_side, torch.where(gravity[:, 0] < 0, 1., -1.))
    j.rise_side.copy_(torch.where(retry, side, j.rise_side))
    j.rise_start.copy_(torch.where(retry, j.age, j.rise_start))
    j.rise_attempts.add_(retry.float())
    age = j.age - j.rise_start
    back = j.rise_side > 0
    t = age - 1.55 * back
    supported = contact | ((j.rise_last_support > j.rise_start) & (j.age - j.rise_last_support <= .12))
    begin = (t >= .92) & supported & ~lifting
    j.rise_lift.copy_(torch.where(retry | ~j.rising, 0.,
                       torch.where(begin, j.age, j.rise_lift)))
    lifting = j.rise_lift > 0
    pre = (((age - .05) / .60).clamp(0, 1) - ((age - .75) / .67).clamp(0, 1)) * back
    lower = ((t - .06) / .62).clamp(0, 1)
    lift = ((t - .92) / .64).clamp(0, 1) * lifting
    # Finish extending smoothly through the catch, even during brief unloading.
    folded = lower * (1 - lift)
    hip = ((135 * pre - 135 * folded) / j.get_up["hip_limit_deg"]).clamp(-1, 1)
    knee_deg = 90 * pre - 39 * folded
    knee = knee_deg / torch.where(knee_deg < 0, 62., 100.)
    legs = torch.stack((hip, knee, hip, knee), 1)
    brake = (.48 * robot.projected_gravity_b[:, 0] + .055 * robot.root_link_ang_vel_b[:, 1]
             + .05 * robot.root_link_lin_vel_b[:, 0]).clamp(-.4, .4)
    # First catch the rotation, then increase velocity feedback once the
    # legs are extended. Compensate for the chassis COM ahead of the axle.
    slow = (.48 * robot.projected_gravity_b[:, 0] + .058 * robot.root_link_ang_vel_b[:, 1]
            + .19 * robot.root_link_lin_vel_b[:, 0] - .009).clamp(-.4, .4)
    brake = torch.lerp(brake, slow, ((t - 2.) / .8).clamp(0, 1))
    phase = torch.where(catch, 3, torch.where(lifting, 2, ((t > .24) & contact).long()))
    j.rise_phase.copy_(phase)
    # Brake during the upward rotation before transferring to balance.
    wheel = torch.where(j.rise_up > .62, brake, .43 * (t > .24) * (t < 1.60))
    wheel = wheel * contact
    blend, loss = j.rise_table[phase].unbind(1)
    blend = torch.where((j.rise_up > .62) & (phase == 2), j.rise_table[3, 0], blend)
    if getattr(j, "teacher_probe", False):
        alpha = j.rising.float()
    else:
        gain = 0. if guide.off or j.manual or getattr(j, "evaluation", False) else getattr(guide, "rise_factor", 0.)
        alpha = (j.rising & ~solo).float() * gain * blend
    guide.rise_demo = (legs, alpha)
    guide.rise_extra = torch.stack((phase, wheel, loss), 1)
    reference = torch.stack((hip, knee, wheel, torch.zeros_like(hip)), 1).repeat(1, 2)
    action.lerp_(reference, alpha[:, None])
    guide.strength.copy_(torch.where(j.rising, alpha, guide.strength))


def guide_rise(j, guide, action, solo):
    if hasattr(j, "rise_table"):
        return phased_rise(j, guide, action, solo)
    # Mirror the sweep on the belly. Retract as the chassis comes upright.
    ramp = ((j.age - .08) / .65).clamp(0, 1)
    sweep = (.5 - .5 * torch.cos(torch.pi * ramp)) * (1 - j.rise_up.clamp(0, 1))
    # On the back the folded knee hits first. Extend it as the hip sweeps
    # so the wheel can reach below that pivot. The belly has no such obstacle.
    back = j.rise_side > 0
    hip = torch.where(back, 115., -62.) * sweep / j.get_up["hip_limit_deg"]
    knee = torch.where(back, .68, .08) * sweep
    reference = torch.stack((hip, knee, hip, knee), 1).clamp(-1, 1)
    gain = 0. if guide.off or j.manual or getattr(j, "evaluation", False) else getattr(guide, "rise_factor", 0.)
    alpha = (j.rising & ~solo).float() * gain * ((1 - j.rise_up) * 5).clamp(0, 1)
    guide.rise_demo = (reference, alpha)
    action[:, guide.slots] = torch.lerp(action[:, guide.slots], reference, alpha[:, None])
    guide.strength.copy_(torch.where(j.rising, alpha, guide.strength))


def limit_sweep(j, action, previous, dt):
    # Limit target steps even during unassisted trials. Delay lines remain normalized.
    speed = j.get_up["slew_deg_s"]
    # No traction with the chassis down and wheels airborne. Avoid spinning
    # unloaded wheels up to full speed just before they strike the floor.
    unloaded = j.rising[:, None] & ~j.support & (j.rise_up[:, None] < .8)
    action[:, 2::4].masked_fill_(unloaded, 0.)
    for start, degrees in ((0, j.get_up["hip_limit_deg"]), (1, 100)):
        limit = speed * dt / degrees
        cmd, old = action[:, start::4], previous[:, start::4]
        cmd.copy_(torch.where(j.rising[:, None], old + (cmd - old).clamp(-limit, limit), cmd))
        # Teach the reachable reference for this step, not the end of a new
        # sweep after a retry. Do not copy the student's residual into labels.
        if hasattr(getattr(j, "guide", None), "rise_extra"):
            label = j.guide.rise_demo[0][:, start::2]
            label.copy_(old + (label - old).clamp(-limit, limit))


def score(j, grounded, gravity, both, dt, gap=None):
    up = -gravity[:, 2]
    error = (j.actual - .2).abs()
    stable = (j.rising & ~grounded & both & (up > .99) & (error <= .015)
              & (j.xy_speed <= .1) & (j.yaw_rate.abs() <= .25) & (j.vz.abs() < .18))
    clear = j.rising & ~grounded
    j.rise_clear.copy_(clear & (j.actual > .14))
    on_wheels = clear & both & (up > .94) & (j.actual > .15)
    # Give a small grace budget per streak for velocity/sensor jitter only.
    pause = (clear & both & (up > .96) & (error < .03) & ~stable & (j.rise_hold > 0)
             & (j.rise_grace + dt <= .10001) & (j.xy_speed < .2)
             & (j.yaw_rate.abs() < .5) & (j.vz.abs() < .3))
    keep = stable | pause
    j.rise_grace.copy_(torch.where(keep, j.rise_grace + dt * pause, 0.))
    j.rise_hold = torch.where(keep, j.rise_hold + dt * stable, 0.)
    j.rise_upright.copy_(torch.where(on_wheels, j.rise_upright + dt, 0.))
    first = (j.rise_upright >= .12 - 1e-5) & (j.rise_paid == 0)
    j.rise_paid.add_(first.float())
    success = j.rise_hold >= j.get_up["hold_s"] - 1e-5
    progress = up.clamp_min(0) + .4 * both * (1 - error / .1).relu()
    if gap is not None:
        j.rise_up.copy_(up)
        progress += .5 * (1 - (gap / .18).clamp(0, 1)).mean(1) + .35 * both
        progress = torch.where((j.age <= dt) | j.fall, 0., progress)
    # Pay each milestone once, including across retries.
    # A broken streak cannot earn the same partial hold twice.
    if not hasattr(j, "rise_best_hold"):
        j.rise_best_hold = torch.zeros_like(j.rise_hold)
    fraction = (j.rise_hold / j.get_up["hold_s"]).clamp_max(1.)
    sustained = (fraction - j.rise_best_hold).relu()
    j.rise_best_hold.copy_(torch.maximum(j.rise_best_hold, fraction))
    progress = progress.clamp(0, 2.25)
    improvement = (progress - j.rise_best).relu()
    j.rise_best.copy_(torch.maximum(j.rise_best, progress))
    for key, value in j.terms.items():
        if key == "effort":
            continue
        rate = 0.
        if key == "level":
            rate = (.4 * improvement + .5 * sustained + 2. * first) / dt - .05
        elif key == "reach":
            rate = 10 * success / dt
        elif key == "failure":
            rate = -(2 + 2 * j.rise_paid) * (j.fall & ~success) / dt
        j.terms[key] = torch.where(j.rising, rate, value)
    return success
