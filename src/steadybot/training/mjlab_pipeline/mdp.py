"""SteadyBot-specific manager terms.

Actor terms deliberately use only signals available on the physical robot.
Simulator truth is confined to rewards and the privileged critic group.
"""

from __future__ import annotations

from .hardware import RADIUS, LEGS
import math

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .robot import ACTIVE_JOINT_MASK, OBSERVED_JOINT_NAMES
from .scene_objects import task_parameters

ROBOT_CFG = SceneEntityCfg("robot")
SUPPORT_MIN_M = 0.115
COLLAPSE_HEIGHT_M = 0.090
_LEG_POSTURE_JOINTS = (
    "left_hip_joint", "left_knee_joint",
    "right_hip_joint", "right_knee_joint",
)


def _robot(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> Entity:
    return env.scene[asset_cfg.name]


def _finite(value: torch.Tensor, limit: float) -> torch.Tensor:
    """Keep one unstable world from poisoning a complete PPO batch."""
    return torch.nan_to_num(
        value, nan=0.0, posinf=limit, neginf=-limit
    ).clamp_(-limit, limit)


def imu_gyro(env) -> torch.Tensor:
    return _finite(env.scene["robot/imu_gyro"].data, 1_000.0)


def imu_accel(env) -> torch.Tensor:
    return _finite(env.scene["robot/imu_accel"].data, 10_000.0)


def _low_pass_sensor(
    env, raw: torch.Tensor, *, state_name: str, time_constant_s: float
) -> torch.Tensor:
    """Causal per-world IMU filter, cached so actor/critic see the same sample."""
    step = env.episode_length_buf
    value_name = f"steadybot_{state_name}_value"
    step_name = f"steadybot_{state_name}_step"
    previous = getattr(env, value_name, None)
    previous_step = getattr(env, step_name, None)
    if previous is None or previous.shape != raw.shape:
        previous = raw.clone()
        previous_step = step.clone()
    changed = step != previous_step
    reset = step == 0
    alpha = 1.0 - math.exp(-float(env.step_dt) / max(time_constant_s, 1.0e-6))
    updated = previous + alpha * (raw - previous)
    updated = torch.where(reset.unsqueeze(1), raw, updated)
    previous = torch.where(changed.unsqueeze(1), updated, previous)
    previous_step = torch.where(changed, step, previous_step)
    setattr(env, value_name, previous)
    setattr(env, step_name, previous_step)
    return previous


def filtered_imu_gyro(env, time_constant_s: float = 0.035) -> torch.Tensor:
    return _low_pass_sensor(
        env, imu_gyro(env), state_name="gyro_filter", time_constant_s=time_constant_s
    )


def filtered_imu_accel(env, time_constant_s: float = 0.080) -> torch.Tensor:
    return _low_pass_sensor(
        env, imu_accel(env), state_name="accel_filter", time_constant_s=time_constant_s
    )


def projected_gravity(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> torch.Tensor:
    return _finite(_robot(env, asset_cfg).data.projected_gravity_b, 1.0)


def _observed_joint_values(env, field: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    ordered_ids = getattr(robot, "_steadybot_observed_joint_ids", None)
    if ordered_ids is None:
        joint_ids, names = robot.find_joints(OBSERVED_JOINT_NAMES)
        by_name = dict(zip(names, joint_ids, strict=True))
        if set(by_name) != set(OBSERVED_JOINT_NAMES):
            raise RuntimeError(f"joint observation set mismatch: {names}")
        ordered_ids = torch.tensor([by_name[name] for name in OBSERVED_JOINT_NAMES],
                                   device=getattr(robot.data, field).device)
        robot._steadybot_observed_joint_ids = ordered_ids
    limit = 500.0 if field == "joint_vel" else 100.0
    return _finite(getattr(robot.data, field)[:, ordered_ids], limit)


def joint_positions_8d(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> torch.Tensor:
    return _observed_joint_values(env, "joint_pos", asset_cfg)


def joint_velocities_8d(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> torch.Tensor:
    return _observed_joint_values(env, "joint_vel", asset_cfg)


def active_joint_mask(env) -> torch.Tensor:
    if not hasattr(env, "_steadybot_active_mask"):
        env._steadybot_active_mask = torch.tensor(ACTIVE_JOINT_MASK, device=env.device, dtype=torch.float32)
    return env._steadybot_active_mask.expand(env.num_envs, -1)


def motion_command(env, command_name: str = "motion") -> torch.Tensor:
    return _finite(env.command_manager.get_command(command_name), 100.0)


def pursuit_observation(env) -> torch.Tensor:
    """Reuse the unused lateral channel only in the policy observation."""
    command = motion_command(env).clone()
    if hasattr(env, "pursuit"):
        path = env.pursuit
        yaw = _robot(env).data.heading_w
        x, y = path.error.unbind(1)
        forward = x * yaw.cos() + y * yaw.sin()
        left = y * yaw.cos() - x * yaw.sin()
        bearing = torch.atan2(left, forward) / math.pi
        tracking = (env.episode_length_buf * env.step_dt > 3) & (path.distance > .02)
        command[:, 1] = torch.where(tracking, bearing, 0.)
    return command


def applied_previous_action(env, action_name: str = "torque") -> torch.Tensor:
    return _finite(
        env.action_manager.get_term(action_name).applied_normalized_action, 1.0
    )


def requested_previous_action(env, action_name: str = "torque") -> torch.Tensor:
    """Last post-bound/deadzone command, including commands awaiting actuation."""
    return _finite(env.action_manager.get_term(action_name).raw_action, 1.0)


def encoder_forward_speed(
    env, wheel_radius_m: float = RADIUS, asset_cfg: SceneEntityCfg = ROBOT_CFG, forward_sign: float = -1.
) -> torch.Tensor:
    velocity = joint_velocities_8d(env, asset_cfg)
    speed = forward_sign * 0.5 * wheel_radius_m * (velocity[:, 2] + velocity[:, 6])
    return speed.unsqueeze(-1)


def privileged_state(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> torch.Tensor:
    """Compact simulator-only critic tail (pose, velocity and applied torque)."""
    robot = _robot(env, asset_cfg)
    term = env.action_manager.get_term("torque")
    return _finite(torch.cat(
        (
            robot.data.root_link_pose_w,
            robot.data.root_link_vel_w,
            robot.data.joint_acc,
            term._delivered_torque,
            term.strength_scale,
            term.battery_scale,
            term.response_time_scale,
            term.dead_zone,
            term.thermal_scale,
            term.delay_jitter_steps.unsqueeze(-1).float(),
            task_parameters(env),
        ),
        dim=-1,
    ), 1.0e4)


def attitude_reward(env, std_rad: float = math.radians(8.0)) -> torch.Tensor:
    # Target the complete upright gravity vector.  Using XY alone makes an
    # upside-down chassis indistinguishable from an upright one and creates a
    # very attractive early-termination loophole for PPO.
    gravity_error = projected_gravity(env) - projected_gravity(env).new_tensor((0.0, 0.0, -1.0))
    return torch.exp(-torch.sum(gravity_error * gravity_error, dim=1) / (std_rad**2))


def level_chassis_reward(env) -> torch.Tensor:
    """Reward a supported chassis level with the gravity horizon during stance."""
    standing = torch.linalg.vector_norm(motion_command(env), dim=1) < 1e-3
    supported = support_height(env) >= 0.12
    return torch.where(standing & supported, attitude_reward(env, math.radians(2.0)), 0.0)


def angular_stability_reward(env, std_rad_s: float = 1.0) -> torch.Tensor:
    gyro = imu_gyro(env)[:, :2]
    return torch.exp(-torch.sum(gyro * gyro, dim=1) / (std_rad_s**2))


def gravity_compensated_accel(env, gravity_m_s2: float = 9.81) -> torch.Tensor:
    """Physical IMU specific force converted to chassis linear acceleration."""
    return _finite(imu_accel(env) + gravity_m_s2 * projected_gravity(env), 1_000.0)


def vertical_acceleration(env) -> torch.Tensor:
    # Project body-frame acceleration onto world up. projected_gravity points down.
    return -torch.sum(gravity_compensated_accel(env) * projected_gravity(env), dim=1)


def vertical_stability_reward(
    env, velocity_std_m_s: float = 0.12, acceleration_std_m_s2: float = 1.5
) -> torch.Tensor:
    vz = _robot(env).data.root_link_lin_vel_w[:, 2]
    az = vertical_acceleration(env)
    error = (vz / velocity_std_m_s).square() + (az / acceleration_std_m_s2).square()
    return torch.exp(-error)


def planar_drift_reward(env, speed_std_m_s: float = 0.08) -> torch.Tensor:
    """Reward a stationary chassis only while the requested command is zero."""
    command = motion_command(env)
    standing = torch.linalg.vector_norm(command, dim=1) < 1.0e-3
    speed = torch.linalg.vector_norm(_robot(env).data.root_link_lin_vel_w[:, :2], dim=1)
    return torch.where(standing, torch.exp(-(speed / speed_std_m_s).square()), 0.0)


def stand_position_error(env) -> torch.Tensor:
    """Bounded distance cost outside a 3 cm balance allowance."""
    xy = _robot(env).data.root_link_pos_w[:, :2]
    distance = torch.linalg.vector_norm(xy - env.steadybot_episode_start_root_pos[:, :2], dim=1)
    excess = (distance - 0.03).clamp_min(0.0)
    stationary = torch.linalg.vector_norm(motion_command(env), dim=1) < 1e-3
    return torch.where(stationary, torch.tanh(excess / 0.30), 0.0)


def leg_symmetry_reward(env, std_rad: float = math.radians(6.0)) -> torch.Tensor:
    """Keep left/right hip and knee posture matched to avoid lateral lean."""
    joints = joint_positions_8d(env)
    difference = torch.stack((joints[:, 0] - joints[:, 4], joints[:, 1] - joints[:, 5]), dim=1)
    return torch.exp(-torch.sum(difference.square(), dim=1) / (std_rad**2))


def attitude_l2(env) -> torch.Tensor:
    """Non-saturating upright error; upside-down is never considered level."""
    gravity = projected_gravity(env)
    error = gravity - gravity.new_tensor((0.0, 0.0, -1.0))
    return torch.sum(error.square(), dim=1)


def angular_motion_l2(env) -> torch.Tensor:
    """Penalize chassis roll/pitch shaking measured by the onboard gyro."""
    return torch.sum(imu_gyro(env)[:, :2].square(), dim=1)


def vertical_motion_l2(env) -> torch.Tensor:
    """Penalize chassis bounce without letting acceleration dominate the scale."""
    vz = _finite(_robot(env).data.root_link_lin_vel_w[:, 2], 100.0)
    az = vertical_acceleration(env)
    return vz.square() + 0.02 * az.square()


def planar_motion_l2(env) -> torch.Tensor:
    """Penalize spatial drift only when the requested motion command is zero."""
    standing = torch.linalg.vector_norm(motion_command(env), dim=1) < 1.0e-3
    velocity_xy = _finite(_robot(env).data.root_link_lin_vel_w[:, :2], 100.0)
    return torch.where(standing, torch.sum(velocity_xy.square(), dim=1), 0.0)


def leg_asymmetry_l2(env) -> torch.Tensor:
    """Direct left/right posture penalty that retains gradient outside 6 degrees."""
    joints = joint_positions_8d(env)
    difference = torch.stack((joints[:, 0] - joints[:, 4], joints[:, 1] - joints[:, 5]), dim=1)
    return torch.sum(difference.square(), dim=1)


def body_height_reward(env, target_m: float = LEGS["heights_m"][1], std_m: float = 0.04) -> torch.Tensor:
    error = _robot(env).data.root_link_pos_w[:, 2] - target_m
    return torch.exp(-(error / std_m) ** 2)


def support_height(env, asset_cfg: SceneEntityCfg = ROBOT_CFG) -> torch.Tensor:
    """Chassis height above the mean wheel axle, independent of terrain height."""
    robot = _robot(env, asset_cfg)
    ids = getattr(robot, "_steadybot_support_bodies", None)
    if ids is None:
        ids, _ = robot.find_bodies(("base", "left_wheel", "right_wheel"), preserve_order=True)
        robot._steadybot_support_bodies = ids
    base, left, right = ids
    z = robot.data.body_link_pos_w[..., 2]
    height = z[:, base] - 0.5 * (z[:, left] + z[:, right])
    # An invalid world must look collapsed until autoreset, never successful.
    return torch.nan_to_num(height, nan=-1.0, posinf=1.0, neginf=-1.0)


def support_height_reward(
    env, minimum_m: float = SUPPORT_MIN_M, collapse_m: float = COLLAPSE_HEIGHT_M
) -> torch.Tensor:
    """Dense recovery signal below the safe-height plateau."""
    scale = max((minimum_m - collapse_m) * 0.5, 1e-6)
    recovery = 2.0 * torch.sigmoid((support_height(env) - minimum_m) / scale)
    return torch.clamp(recovery, max=1.0)


def collapse_penalty(
    env, minimum_m: float = SUPPORT_MIN_M, collapse_m: float = COLLAPSE_HEIGHT_M
) -> torch.Tensor:
    height = support_height(env)
    deficit = torch.clamp((minimum_m - height) / minimum_m, min=0.0)
    # The indicator makes every dwell step below the termination threshold
    # expensive; the smooth deficit still guides recovery before that point.
    collapsed = (height < collapse_m).float()
    return collapsed + deficit.square()


def stationary_support_reward(env) -> torch.Tensor:
    """Couple positive support reward to the existing Stand stability scales.

    Rational attenuation retains a recovery gradient beyond the target band.
    Uses ground-truth motion, with 5cm/s velocity and 2-degree attitude scales
    from the current morphology-specific evaluation targets.
    """
    robot = _robot(env)
    velocity = _finite(robot.data.root_link_lin_vel_w, 100.0)
    gravity_error = projected_gravity(env) - velocity.new_tensor((0., 0., -1.))
    error = (velocity.square().sum(dim=1) / 0.05**2
             + gravity_error.square().sum(dim=1) / math.radians(2.0)**2)
    standing = torch.linalg.vector_norm(motion_command(env), dim=1) < 1e-3
    return torch.where(standing, support_height_reward(env) / (1.0 + error), 0.0)


def joint_limit_proximity_penalty(
    env, margin_fraction: float = 0.15, asset_cfg: SceneEntityCfg = ROBOT_CFG
) -> torch.Tensor:
    """Penalize only hip/knee proximity to hard limits; wheels/hip-roll excluded."""
    robot = _robot(env, asset_cfg)
    ids = getattr(robot, "_steadybot_posture_ids", None)
    if ids is None:
        indices, _ = robot.find_joints(_LEG_POSTURE_JOINTS, preserve_order=True)
        ids = torch.as_tensor(indices, dtype=torch.long, device=robot.data.joint_pos.device)
        robot._steadybot_posture_ids = ids
    q = robot.data.joint_pos[:, ids]
    limits = robot.data.joint_pos_limits[:, ids]
    width = torch.clamp(limits[..., 1] - limits[..., 0], min=1e-6)
    margin = margin_fraction * width
    distance = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
    proximity = torch.clamp((margin - distance) / margin, min=0.0, max=1.0)
    return torch.nan_to_num(
        proximity.square().sum(dim=1), nan=float(len(ids)), posinf=float(len(ids))
    )


def velocity_tracking_reward(env, std_m_s: float = 0.25) -> torch.Tensor:
    command = motion_command(env)
    robot = _robot(env)
    vx = robot.data.root_link_lin_vel_b[:, 0]
    error = vx - command[:, 0]
    return torch.exp(-(error / std_m_s) ** 2)


def yaw_tracking_reward(env, std_rad_s: float = 0.4) -> torch.Tensor:
    command = motion_command(env)
    wz = _robot(env).data.root_link_ang_vel_b[:, 2]
    return torch.exp(-((wz - command[:, 2]) / std_rad_s) ** 2)


def yaw_rate_error_l2(env) -> torch.Tensor:
    wz = _robot(env).data.root_link_ang_vel_b[:, 2]
    return (wz - motion_command(env)[:, 2]).square()


def action_rate_l2(env) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(delta * delta, dim=1)


def torque_l2(env) -> torch.Tensor:
    torque = env.action_manager.get_term("torque")._delivered_torque
    return torch.sum(torque * torque, dim=1)


def failure_termination_cost(env) -> torch.Tensor:
    """One-shot failure indicator normalized so its JSON weight is per event."""
    if hasattr(env, "pursuit"):
        outcome = episode_outcome(env)
        return ((outcome == 3) | (outcome == 4)).float() / env.step_dt
    return env.termination_manager.terminated.float() / max(float(env.step_dt), 1.0e-6)


OUTCOMES = ("none", "success", "route_incomplete", "target_lost", "fall",
            "invalid_physics", "timeout", "scenario")


def episode_outcome(env):
    tm = env.termination_manager
    result = torch.zeros_like(env.episode_length_buf)
    result = torch.where(tm.time_outs, 6, result)
    if hasattr(env, "pursuit"):
        result = torch.where(tm.get_term("scenario"), 2, result)
        result = torch.where(env.steadybot_course_complete, 1, result)
        if "target_lost" in tm.active_terms:
            result = torch.where(tm.get_term("target_lost"), 3, result)
        result = torch.where(env.pursuit.fallen, 4, result)
    else:
        result = torch.where(tm.get_term("scenario"), 7, result)
        if hasattr(getattr(env, "jump", None), "fall"):
            result = torch.where(tm.get_term("scenario") & env.jump.fall, 4, result)
        program = env.cfg.commands["motion"].scenario_program
        if program and program.get("family") == "stand":
            from .scenario_runtime import scenario_condition
            result = torch.where(tm.get_term("scenario") & scenario_condition(env, {"operator": "fallen"}), 4, result)
    result = torch.where(tm.get_term("collapse"), 4, result)
    return torch.where(tm.get_term("invalid_physics"), 5, result)


def completed_episode_count(env):
    outcome = episode_outcome(env)
    if hasattr(env, "pursuit"):
        env.steadybot_course_complete &= outcome == 1
    if not hasattr(env, "last_episode_outcome"):
        env.last_episode_outcome = torch.zeros_like(outcome)
        env.outcome_counts = torch.zeros(len(OUTCOMES), device=outcome.device, dtype=torch.long)
    env.last_episode_outcome = torch.where(outcome != 0, outcome, env.last_episode_outcome)
    env.outcome_counts.scatter_add_(0, outcome, (outcome != 0).long())
    return env.outcome_counts.sum().float().expand_as(outcome)


def completed_outcome_fraction(env, code):
    return (env.outcome_counts[code] / env.outcome_counts.sum().clamp_min(1)).expand_as(env.episode_length_buf)


def camera_horizon_error(env) -> torch.Tensor:
    return torch.linalg.vector_norm(projected_gravity(env)[:, :2], dim=1)


def fallen(env, limit_angle_rad: float = math.radians(65.0)) -> torch.Tensor:
    gravity_z = projected_gravity(env)[:, 2]
    # MJLab expresses world gravity (down) in the body frame, so an upright
    # chassis has z=-1 rather than +1.
    return gravity_z > -math.cos(limit_angle_rad)


def invalid_physics_state(
    env,
    max_joint_speed_rad_s: float = 500.0,
    max_acceleration: float = 1.0e7,
) -> torch.Tensor:
    """Terminate only worlds whose numerical state can poison a PPO batch.

    A large native Warp batch eventually samples rare contact configurations.
    If one of those becomes numerically unstable, autoreset that world before
    observations are computed instead of allowing a single NaN to abort the
    complete training run.
    """
    data = env.sim.data
    qpos_finite = torch.isfinite(data.qpos).all(dim=1)
    qvel_finite = torch.isfinite(data.qvel).all(dim=1)
    qacc_finite = torch.isfinite(data.qacc).all(dim=1)
    force_finite = torch.isfinite(data.actuator_force).all(dim=1)
    excessive_velocity = torch.abs(data.qvel).amax(dim=1) > max_joint_speed_rad_s
    excessive_acceleration = torch.abs(data.qacc).amax(dim=1) > max_acceleration
    invalid = ~(
        qpos_finite & qvel_finite & qacc_finite & force_finite
    ) | excessive_velocity | excessive_acceleration
    env.extras["invalid_physics"] = invalid
    return invalid


def collapsed_support(
    env,
    program_document: dict | None = None,
    threshold_m: float = COLLAPSE_HEIGHT_M,
    dwell_s: float = 0.25,
) -> torch.Tensor:
    """Terminate persistent collapse only in phases that require supported posture."""
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    if program_document is not None:
        family = program_document.get("family")
        if family == "jump_land":
            active.zero_()
            # Crouch, launch, flight and landing/settling legitimately pass
            # below stand height.  Re-enable collapse only after the task has
            # explicitly transitioned back to supported locomotion.
            allowed = {"stand", "drive", "hold"}
        elif family == "get_up":
            active.zero_()
            allowed = {"hold", "stand", "drive"}
        else:
            allowed = set()
        if allowed:
            for scenario_id, scenario in enumerate(program_document["scenarios"]):
                for phase_id, phase in enumerate(scenario["phases"]):
                    if phase["id"] in allowed:
                        active |= (
                            (env.steadybot_scenario_ids == scenario_id)
                            & (env.steadybot_phase_index == phase_id)
                        )
    jump = getattr(env, "jump", None)
    if getattr(jump, "get_up", None):
        active &= ~jump.rising
    below = active & (support_height(env) < threshold_m)
    counter = getattr(
        env,
        "steadybot_collapse_steps",
        torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
    )
    counter = torch.where(below, counter + 1, torch.zeros_like(counter))
    env.steadybot_collapse_steps = counter
    return counter >= max(1, math.ceil(dwell_s / float(env.step_dt)))


def mean_abs_attitude(env) -> torch.Tensor:
    return camera_horizon_error(env)


def absolute_vertical_speed(env) -> torch.Tensor:
    return torch.abs(_finite(_robot(env).data.root_link_lin_vel_w[:, 2], 100.0))


def absolute_vertical_acceleration(env) -> torch.Tensor:
    return torch.abs(_finite(vertical_acceleration(env), 1_000.0))


def planar_speed(env) -> torch.Tensor:
    velocity_xy = _finite(_robot(env).data.root_link_lin_vel_w[:, :2], 100.0)
    return torch.linalg.vector_norm(velocity_xy, dim=1)


def absolute_roll(env) -> torch.Tensor:
    gravity = projected_gravity(env)
    return torch.abs(torch.atan2(-gravity[:, 1], -gravity[:, 2]))


def absolute_pitch(env) -> torch.Tensor:
    gravity = projected_gravity(env)
    return torch.abs(torch.atan2(
        gravity[:, 0], torch.sqrt(gravity[:, 1].square() + gravity[:, 2].square())
    ))


def base_z(env) -> torch.Tensor:
    return _finite(_robot(env).data.root_link_pos_w[:, 2], 100.0)


def linear_acceleration_magnitude(env) -> torch.Tensor:
    return torch.linalg.vector_norm(gravity_compensated_accel(env), dim=1)


def linear_jerk_magnitude(env) -> torch.Tensor:
    """Causal high-frequency vibration metric, evaluated at most once per env step."""
    acceleration = gravity_compensated_accel(env)
    step = env.episode_length_buf
    previous = getattr(env, "steadybot_jerk_previous_accel", None)
    previous_step = getattr(env, "steadybot_jerk_previous_step", None)
    cached = getattr(env, "steadybot_jerk_value", None)
    if previous is None or previous.shape != acceleration.shape:
        previous = acceleration.clone()
        previous_step = step.clone()
        cached = torch.zeros(env.num_envs, device=env.device)
    changed = step != previous_step
    value = torch.linalg.vector_norm(
        (acceleration - previous) / max(float(env.step_dt), 1.0e-6), dim=1
    )
    value = torch.where((step == 0) | ~changed, torch.zeros_like(value), value)
    cached = torch.where(changed, value, cached)
    previous = torch.where(changed.unsqueeze(1), acceleration, previous)
    previous_step = torch.where(changed, step, previous_step)
    env.steadybot_jerk_previous_accel = previous
    env.steadybot_jerk_previous_step = previous_step
    env.steadybot_jerk_value = _finite(cached, 100_000.0)
    return env.steadybot_jerk_value


def linear_acceleration_l2(env, scale_m_s2: float = 10.0) -> torch.Tensor:
    """Bounded vibration cost with a scale near one body-weight acceleration."""
    normalized = linear_acceleration_magnitude(env) / scale_m_s2
    return torch.clamp(normalized.square(), max=25.0)


def linear_jerk_l2(env, scale_m_s3: float = 200.0) -> torch.Tensor:
    """Bounded high-frequency shake cost; causal state is shared with telemetry."""
    normalized = linear_jerk_magnitude(env) / scale_m_s3
    return torch.clamp(normalized.square(), max=25.0)


def robot_contact_count(env) -> torch.Tensor:
    from .scenario_runtime import contact_count
    return contact_count(env, (".*",), ())


def airborne_state(env) -> torch.Tensor:
    from .scenario_runtime import contact_count
    return (contact_count(env, (".*(?:wheel|foot).*",), ()) < 1.0).float()


def task_scenario_id(env) -> torch.Tensor:
    return task_parameters(env)[:, 0]


def task_difficulty(env) -> torch.Tensor:
    level = torch.as_tensor(getattr(env, "steadybot_curriculum_level", 1.0), device=env.device)
    return level.expand(env.num_envs)



def task_primary_parameter(env) -> torch.Tensor:
    """Obstacle height, ramp angle, drop height or mean roughness."""
    return task_parameters(env)[:, 1]


def upright_completion_reward(env, std: float = 0.35) -> torch.Tensor:
    error = 1.0 + projected_gravity(env)[:, 2]
    return torch.exp(-(error / std) ** 2)


def jump_progress_reward(env, target_up_velocity: float = 0.8) -> torch.Tensor:
    vz = _robot(env).data.root_link_lin_vel_w[:, 2]
    return torch.clamp(vz / target_up_velocity, min=0.0, max=1.0)


def landing_settling_reward(env, std_rad_s: float = 1.5) -> torch.Tensor:
    velocity = _robot(env).data.root_link_vel_w
    motion = torch.sum(velocity[:, 2:5] ** 2, dim=1)
    return torch.exp(-motion / (std_rad_s**2))


def standing_time_reward(env) -> torch.Tensor:
    """Pay only for new episode records in supported upright standing."""
    from .scenario_runtime import scenario_condition

    upright = scenario_condition(env, {"operator": "upright", "max": 0.14})
    standing = upright & (support_height(env) >= 0.12)
    if not hasattr(env, "steadybot_standing_steps"):
        env.steadybot_standing_steps = torch.zeros_like(env.episode_length_buf)
        env.steadybot_standing_record = torch.zeros_like(env.episode_length_buf)
    streak = env.steadybot_standing_steps
    record = env.steadybot_standing_record
    streak.copy_(torch.where(standing, streak + 1, 0))
    dt = float(env.step_dt)
    interval = -10.0 * math.expm1(-dt / 10.0)
    if env.cfg.scale_rewards_by_dt:
        interval /= dt
    reward = torch.where(streak > record, interval * torch.exp(record * (-dt / 10.0)), 0.0)
    torch.maximum(record, streak, out=record)
    if hasattr(env, "extras"):
        env.extras["standing_record_s"] = record * dt
        env.extras["episode_duration_s"] = env.episode_length_buf * dt
        tm = env.termination_manager
        env.extras["physical_fall"] = tm.get_term("collapse") | (
            env.pursuit.fallen if hasattr(env, "pursuit") else tm.get_term("scenario"))
    return reward


def follow_distance(env):
    return torch.exp(-env.pursuit.distance / .40)


def follow_distance_quartic(env):
    path = env.pursuit
    cost = path.distance.pow(4)
    if path.recovery:
        inner = path.recovery["inner_radius_m"]
        weight = ((path.distance-inner)/(path.limits["fade_end_m"]-inner)).clamp(0, 1)
        speed = (path.approach_speed/path.recovery["full_bonus_speed_m_s"]).clamp(-1, 1)
        cost = cost * (1 - path.recovery["max_penalty_refund"] * weight * speed)
    return cost


def follow_velocity(env):
    actual = _robot(env).data.root_link_lin_vel_w[:, :2]
    return torch.exp(-((actual - env.pursuit.velocity) / .30).square().sum(1))


_REWARD_OPERATORS = {
    "follow_distance": follow_distance,
    "follow_distance_quartic": follow_distance_quartic,
    "follow_velocity": follow_velocity,
    "standing_time": standing_time_reward,
    "camera_horizon": attitude_reward,
    "level_chassis": level_chassis_reward,
    "angular_stability": angular_stability_reward,
    "body_height": body_height_reward,
    "support_height": support_height_reward,
    "stationary_support": stationary_support_reward,
    "collapse": collapse_penalty,
    "joint_limit": joint_limit_proximity_penalty,
    "velocity_tracking": velocity_tracking_reward,
    "yaw_tracking": yaw_tracking_reward,
    "yaw_rate_error_l2": yaw_rate_error_l2,
    "action_rate": action_rate_l2,
    "torque": torque_l2,
    "vertical_stability": vertical_stability_reward,
    "planar_drift": planar_drift_reward,
    "stand_position_error": stand_position_error,
    "leg_symmetry": leg_symmetry_reward,
    "attitude_l2": attitude_l2,
    "angular_motion_l2": angular_motion_l2,
    "vertical_motion_l2": vertical_motion_l2,
    "planar_motion_l2": planar_motion_l2,
    "leg_asymmetry_l2": leg_asymmetry_l2,
    "landing_settling": landing_settling_reward,
    "jump_progress": jump_progress_reward,
    "upright_completion": upright_completion_reward,
    "failure_termination": failure_termination_cost,
    "linear_acceleration_l2": linear_acceleration_l2,
    "linear_jerk_l2": linear_jerk_l2,
    "unintended_airborne": airborne_state,
}


def reward_coefficients(operator, document):
    return tuple(float(s.get("rewards", {}).get(operator, 0.0)) for s in document["scenarios"])


def scenario_reward(env, operator: str, program_document: dict, coefficients=None) -> torch.Tensor:
    """Apply the validated reward and its precomputed scenario coefficients."""
    value = _weighted_scenario_reward(env, operator, program_document, coefficients)
    if "pursuit_limits" in program_document:
        return torch.where(value > 0, value * env.pursuit.positive_scale, value)
    return value


_POSTURE_COLUMNS = {"attitude_l2": 0, "camera_horizon": 1, "leg_asymmetry_l2": 2, "leg_symmetry": 3}


def _weighted_scenario_reward(env, operator, program_document, coefficients):
    if operator == "custom_counters":
        from .scenario_runtime import update_scenario_counters
        return update_scenario_counters(env, program_document)
    if operator in _POSTURE_COLUMNS and str(env.device).startswith("cuda") and program_document.get("family") == "stand":
        from .drive_kernel import posture_rewards
        if getattr(env, "_posture_step", None) != env.common_step_counter:
            env._posture_rewards = posture_rewards(projected_gravity(env), joint_positions_8d(env))
            env._posture_step = env.common_step_counter
        raw = env._posture_rewards[_POSTURE_COLUMNS[operator]]
    else:
        raw = _REWARD_OPERATORS[operator](env)
    if operator in {
        "support_height", "collapse", "joint_limit", "vertical_stability",
        "vertical_motion_l2", "planar_motion_l2", "linear_acceleration_l2",
        "linear_jerk_l2", "unintended_airborne",
    }:
        family = program_document.get("family")
        if family in {"jump_land", "get_up"}:
            required = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            allowed = {"settle", "stand", "drive", "hold"}
            for scenario_id, scenario in enumerate(program_document["scenarios"]):
                for phase_id, phase in enumerate(scenario["phases"]):
                    if phase["id"] in allowed:
                        required |= (
                            (env.steadybot_scenario_ids == scenario_id)
                            & (env.steadybot_phase_index == phase_id)
                        )
            raw = raw * required
    if coefficients is None:
        coefficients = reward_coefficients(operator, program_document)
    first = coefficients[0]
    if all(value == first for value in coefficients):
        return raw if first == 1.0 else raw * first
    cache = getattr(env, "steadybot_reward_tables", None)
    if cache is None:
        env.steadybot_reward_tables = cache = {}
    if coefficients not in cache:
        cache[coefficients] = raw.new_tensor(coefficients)
    return raw * cache[coefficients][env.steadybot_scenario_ids]
