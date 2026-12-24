"""Fused CUDA kernels for posture rewards and the per-substep actuator model."""

import torch
import warp as wp


@wp.kernel
def posture(gravity: wp.array2d(dtype=float), joints: wp.array2d(dtype=float),
            output: wp.array2d(dtype=float)):
    world = wp.tid()
    vertical = gravity[world, 2] + 1.0
    tilt = gravity[world, 0] ** 2.0 + gravity[world, 1] ** 2.0 + vertical ** 2.0
    hip = joints[world, 0] - joints[world, 4]
    knee = joints[world, 1] - joints[world, 5]
    asymmetry = hip * hip + knee * knee
    output[0, world] = tilt
    output[1, world] = wp.exp(-tilt / (wp.radians(8.0) * wp.radians(8.0)))
    output[2, world] = asymmetry
    output[3, world] = wp.exp(-asymmetry / (wp.radians(6.0) * wp.radians(6.0)))


def posture_rewards(gravity, joints):
    output = gravity.new_empty((4, gravity.size(0)))
    wp.launch(posture, dim=gravity.size(0), inputs=[
        wp.from_torch(gravity), wp.from_torch(joints), wp.from_torch(output)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(gravity.device)))
    return output


@wp.kernel
def drive(
    commands: wp.array3d(dtype=float), cursor: int, jitter: wp.array(dtype=wp.int64),
    joints: wp.array(dtype=wp.int64), slots: wp.array(dtype=wp.int64),
    position: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float),
    limits: wp.array2d(dtype=float), speeds: wp.array2d(dtype=float),
    battery: wp.array2d(dtype=float), strength: wp.array2d(dtype=float),
    thermal: wp.array2d(dtype=float), response: wp.array2d(dtype=float),
    sag_factor: float, soft: float, hard: float, backlash: float, dt: float,
    wheel_time: float, wheel_slew: float,
    response_time: float, slew: float, coulomb: float, stribeck: float,
    stribeck_speed: float, viscosity: float,
    previous: wp.array2d(dtype=float), remaining: wp.array2d(dtype=float),
    applied: wp.array2d(dtype=float), delivered: wp.array2d(dtype=float),
    normalized: wp.array2d(dtype=float),
    voltage: float, params: wp.array2d(dtype=float), gains: wp.array2d(dtype=float),
    diagnostic: wp.array3d(dtype=float), leg_kd: wp.array(dtype=float), push_gain: wp.array(dtype=float),
    trials: wp.array2d(dtype=float),
    pi_state: wp.array3d(dtype=float),
    power: wp.array(dtype=float),
):
    world, motor = wp.tid()
    # Joint order in MuJoCo and command slots in the eight-output policy can differ.
    joint = int(joints[motor])
    slot = int(slots[motor])
    index = (cursor + commands.shape[0] - int(jitter[world])) % commands.shape[0]
    speed = velocity[world, joint]
    maximum = limits[0, motor]
    command = commands[index, world, slot]
    requested = command * maximum
    tau = response_time
    slew_rate = slew
    wheel = False
    error = float(0.0)
    integrate = False
    ki = float(0.0)
    side = motor // 4
    # Zero voltage denotes the original direct-torque path, with no MIT buffers.
    if voltage > 0.0:
        q = position[world, joint]
        goal = command * wp.where(command < 0.0, -params[motor, 0], params[motor, 1])
        diagnostic[world, motor, 0] = goal
        diagnostic[world, motor, 1] = q
        kp = params[motor, 2]
        kd = params[motor, 3]
        # Only the matched evaluation supplies per-world overrides.
        if trials.shape[0] > 0:
            if trials.shape[1] == 5 or motor == 2 or motor == 6:
                slew_rate = trials[world, 4]
            if motor == 2 or motor == 6:
                kd = trials[world, 0]
            elif motor == 3 or motor == 7:
                kp = trials[world, 3]
            else:
                kp = trials[world, 1]
                kd = trials[world, 2]
        if kp > 0.0:
            if motor != 3 and leg_kd[world] > 0.0:
                kd = leg_kd[world]
                kp *= push_gain[world]
            requested = (kp * gains[world, 0] * (goal - q)
                         - kd * gains[world, 1] * speed)
        elif kd == 0.0 and (motor == 2 or motor == 6) and commands.shape[2] == 8 and params.shape[0] == 8:
            # Traction rewards still consume encoder speed, never wheel angle.
            diagnostic[world, motor, 0] = requested
            diagnostic[world, motor, 1] = speed
            wheel = True
            tau = wheel_time
            slew_rate = wheel_slew
        elif kd > 0.0:
            wheel = True
            tau = wheel_time
            if trials.shape[0] == 0:
                slew_rate = wheel_slew
            elif trials.shape[1] == 6:
                # The six-column sweep varies only the wheels.
                tau = trials[world, 5]
            ki = pi_state[world, side, 3]
            diagnostic[world,motor,1] = speed
            error = goal - speed
            requested = kd * gains[world,1] * error
            if ki > 0.0:
                integrate = pi_state[world, side, 2] > 0.0 and goal != 0.0
                if not integrate or goal * pi_state[world, side, 1] < 0.0:
                    pi_state[world, side, 0] = 0.0
                pi_state[world, side, 1] = goal
                requested += pi_state[world, side, 0]
    envelope = wp.clamp(1.0 - wp.abs(speed) / speeds[0, motor], 0.0, 1.0)
    # Saturated PD requests cannot draw more than the current limit.
    sag = wp.clamp(battery[world, 0] * wp.where(voltage > 0.0, voltage, 1.0) - sag_factor * wp.min(wp.abs(requested) / maximum, 1.0), 0.0, 1.2)
    limit = maximum * envelope * sag * strength[world, 0] * thermal[world, 0]
    if voltage > 0.0:
        limit = wp.min(limit, wp.min(maximum, params[motor, 4]))
        diagnostic[world, motor, 2] = requested
        limit = wp.min(limit, power[motor] / wp.max(wp.abs(speed), 1.e-6))
        diagnostic[world, motor, 3] = wp.where(wp.abs(requested) > limit, 1.0, 0.0)
    target = wp.clamp(requested, -limit, limit)
    if motor == 3 or motor == 7:
        roll = position[world, joint]
        if target * roll > 0.0 and wp.abs(roll) > soft:
            target *= wp.clamp((hard - wp.abs(roll)) / wp.max(hard - soft, 1.e-6), 0.0, 1.0)
    # On reversal, the joint must traverse the backlash gap before torque builds up.
    gap = remaining[world, motor]
    if target * previous[world, motor] < 0.0:
        gap = backlash
    if target != 0.0:
        previous[world, motor] = wp.sign(target)
    # An energized motor can cross the gap even with a stationary output.
    takeup = wp.abs(speed)
    if wheel and target != 0.0:
        takeup = wp.max(takeup, 0.5)
    gap = wp.max(0.0, gap - takeup * dt)
    remaining[world, motor] = gap
    if integrate:
        integral = pi_state[world, side, 0]
        if gap <= 0.0 and (wp.abs(requested) < limit or requested * error < 0.0):
            integral += ki * error * dt
        pi_state[world, side, 0] = wp.clamp(integral, -limit, limit)
    if gap > 0.0:
        target = 0.0
    alpha = 1.0 - wp.exp((-dt / tau) / response[world, 0])
    torque = applied[world, motor]
    torque += wp.clamp(alpha * (target - torque), -slew_rate * dt, slew_rate * dt)
    if voltage > 0.0:
        torque = wp.clamp(torque, -limit, limit)
    applied[world, motor] = torque
    ratio = speed / stribeck_speed
    friction = viscosity * speed + (coulomb + stribeck * wp.exp(-ratio * ratio)) * wp.tanh(speed / 0.02)
    output = wp.clamp(torque - friction, -maximum, maximum)
    delivered[world, motor] = output
    normalized[world, slot] = output / maximum


def apply_drive(term):
    cfg = term.cfg
    data = term._entity.data
    if not hasattr(term, "_drive_arrays"):
        term._drive_arrays = [wp.from_torch(value) for value in (
            term._delay, term.delay_jitter_steps, term._target_ids, term._active_indices,
            term._active_limits, term._speed_limits, term.battery_scale, term.strength_scale,
            term.thermal_scale, term.response_time_scale, term._previous_target_sign,
            term._backlash_remaining, term._applied_torque, term._delivered_torque, term._applied_normalized)]
        term._mit_arrays = ([wp.from_torch(x) for x in (term.mit_params, term.mit_gains, term.mit_diag, term.mit_leg_kd, term.mit_push_gain)]
                            if cfg.mit_mode else [None, None, None, None, None])
    arrays = term._drive_arrays
    cursor = (term._delay_index - 1 - cfg.delay_steps) % term._delay.shape[0]
    wheel = cfg.wheel_velocity or cfg.wheel_torque or {}
    wp.launch(drive, dim=term._applied_torque.shape, inputs=[
        arrays[0], cursor, *arrays[1:4], wp.from_torch(data.joint_pos), wp.from_torch(data.joint_vel),
        *arrays[4:10], cfg.battery_sag_fraction, cfg.hip_roll_soft_limit_rad, cfg.hip_roll_hard_limit_rad,
        cfg.backlash_rad, term._env.physics_dt,
        wheel.get("response_time_s", cfg.response_time_s),
        wheel.get("max_slew_nm_s", cfg.max_slew_nm_s), cfg.response_time_s, cfg.max_slew_nm_s,
        cfg.coulomb_friction_nm, cfg.stribeck_friction_nm, cfg.stribeck_speed_rad_s,
        cfg.viscous_friction_nm_s_rad, *arrays[10:],
        cfg.mit_mode["voltage_v"] / 24. if cfg.mit_mode else 0., *term._mit_arrays,
        getattr(term, 'mit_trials', None),
        wp.from_torch(term.wheel_pi) if cfg.mit_mode else None,
        wp.from_torch(term.motor_power) if cfg.mit_mode else None],
        stream=wp.stream_from_torch(torch.cuda.current_stream(term.device)))
    term._entity.set_joint_effort_target(term._delivered_torque, joint_ids=term._target_ids)
