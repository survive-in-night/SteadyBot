"""Typed controller configuration for revision 30.

V29 retains the GROUND/AIRBORNE/LANDING state machine, IMU-predicted
forward velocity and contact-aware leg load compensation. Runtime contact state
uses only IMU and joint-encoder geometry; MuJoCo contact forces remain unused.
"""

from dataclasses import dataclass

CURRENT_CONTROLLER_REVISION = 30


@dataclass(frozen=True)
class PIDConfig:
    kp: float
    ki: float
    kd: float
    output_limit: float
    integral_limit: float
    derivative_filter_alpha: float = 0.0


@dataclass(frozen=True)
class MotionProfileConfig:
    max_reference_speed_m_s: float
    command_deadband_m_s: float
    max_accel_m_s2: float
    max_decel_m_s2: float
    max_jerk_m_s3: float
    hold_capture_speed_m_s: float
    hold_capture_reference_speed_m_s: float
    hold_capture_dwell_s: float
    hold_feedback_full_speed_m_s: float
    hold_feedback_zero_speed_m_s: float
    hold_position_gain_s_inv: float
    hold_velocity_correction_limit_m_s: float
    position_error_limit_m: float


@dataclass(frozen=True)
class ForwardVelocityObserverConfig:
    innovation_full_m_s: float
    innovation_zero_m_s: float
    side_disagreement_full_m_s: float
    side_disagreement_zero_m_s: float
    prediction_accel_limit_m_s2: float
    imu_accel_filter_tau_s: float
    max_encoder_correction_accel_m_s2: float
    min_encoder_confidence: float
    init_speed_limit_m_s: float
    gravity_m_s2: float


@dataclass(frozen=True)
class SagittalModelConfig:
    """Reduced wheeled-inverted-pendulum parameters in SI units."""

    pendulum_mass_kg: float
    pendulum_com_height_m: float
    pendulum_pitch_inertia_kg_m2: float
    wheel_mass_each_kg: float
    wheel_axial_inertia_each_kg_m2: float
    wheel_radius_m: float
    gravity_m_s2: float


@dataclass(frozen=True)
class PostureDynamicsConfig:
    """Encoder-driven articulated-body model used by the LQI scheduler."""

    base_mass_kg: float
    base_com_x_m: float
    base_com_z_m: float
    base_pitch_inertia_kg_m2: float
    upper_link_mass_each_kg: float
    lower_link_mass_each_kg: float
    link_pitch_inertia_each_kg_m2: float
    upper_link_length_m: float
    lower_link_length_m: float
    upper_nominal_angle_rad: float
    knee_nominal_relative_angle_rad: float
    hip_gain_nodes_rad: tuple[float, ...]
    hip_filter_tau_s: float


@dataclass(frozen=True)
class SagittalLQIConfig:
    """LQI design scales. Q and R are derived as inverse squared scales."""

    model: SagittalModelConfig
    pitch_scale_rad: float
    folded_pitch_scale_rad: float
    folded_pitch_scale_start_hip_rad: float
    pitch_rate_scale_rad_s: float
    velocity_scale_m_s: float
    velocity_integral_scale_m: float
    common_torque_scale_nm: float
    brake_pitch_scale_rad: float
    brake_pitch_rate_scale_rad_s: float
    brake_velocity_scale_m_s: float
    brake_velocity_integral_scale_m: float
    brake_velocity_damping_ratio: float
    brake_velocity_damping_ratio_low_speed: float
    brake_damping_full_speed_m_s: float
    velocity_integral_limit_m: float
    common_torque_slew_nm_s: float
    accel_feedforward_scale: float
    disturbance_estimator_tau_s: float
    disturbance_estimator_dwell_s: float
    posture_dynamics: PostureDynamicsConfig


@dataclass(frozen=True)
class FallenSafetyConfig:
    enter_pitch_rad: float
    enter_roll_rad: float
    enter_dwell_s: float
    leg_damping_nm_per_rad_s: float
    leg_torque_limit_nm: float


@dataclass(frozen=True)
class ContactPhaseConfig:
    gravity_m_s2: float
    accel_norm_airborne_m_s2: float
    accel_norm_ground_m_s2: float
    extension_ground_m: float
    extension_airborne_m: float
    confidence_fall_tau_s: float
    confidence_rise_tau_s: float
    airborne_enter_confidence: float
    landing_enter_confidence: float
    transition_dwell_s: float
    landing_settle_s: float
    flight_retract_m: float
    landing_vertical_damping_scale: float
    airborne_pitch_pid: PIDConfig
    airborne_wheel_speed_soft_rad_s: float
    airborne_wheel_speed_hard_rad_s: float


@dataclass(frozen=True)
class LongitudinalFeedbackConfig:
    profile: MotionProfileConfig
    observer: ForwardVelocityObserverConfig
    lqi: SagittalLQIConfig
    translation_full_gain_pitch_rad: float
    translation_zero_gain_pitch_rad: float
    translation_full_gain_pitch_rate_rad_s: float
    translation_zero_gain_pitch_rate_rad_s: float
    total_mass_kg: float
    com_height_above_axle_m: float
    gravity_m_s2: float
    wheel_radius_m: float
    support_shift_actuation_sign: float
    support_model_scale: float


@dataclass(frozen=True)
class JointTorqueControlConfig:
    normal_limit_nm: float
    max_possible_nm: float
    slew_rate_nm_s: float


@dataclass(frozen=True)
class LegTorqueControlConfig:
    hip: JointTorqueControlConfig
    knee: JointTorqueControlConfig


@dataclass(frozen=True)
class LegBalanceConfig:
    pitch_to_axle_pid: PIDConfig
    pitch_actuation_sign: float
    total_axle_shift_limit_m: float
    support_target_slew_m_s: float
    upper_link_length_m: float
    lower_link_length_m: float
    upper_nominal_angle_rad: float
    knee_nominal_relative_angle_rad: float
    pitch_support_integral_gain_m_per_rad_s: float
    pitch_support_integral_limit_m: float
    pitch_support_integral_leak_tau_s: float


@dataclass(frozen=True)
class LegTaskSpaceConfig:
    x_stiffness_n_m: float
    folded_x_stiffness_n_m: float
    folded_stiffness_start_hip_rad: float
    x_damping_n_s_m: float
    z_stiffness_n_m: float
    z_damping_n_s_m: float
    x_force_limit_n: float
    z_force_limit_n: float
    joint_viscous_damping_nm_per_rad_s: float
    hip_soft_min_rad: float
    hip_soft_max_rad: float
    knee_soft_min_rad: float
    knee_soft_max_rad: float
    soft_stop_stiffness_nm_rad: float
    soft_stop_damping_nm_per_rad_s: float
    hip_reference_speed_rad_s: float
    hip_reference_accel_rad_s2: float
    knee_bias_weight: float


@dataclass(frozen=True)
class LegLoadCompensationConfig:
    total_robot_mass_kg: float
    upper_link_mass_kg: float
    lower_link_mass_kg: float
    wheel_module_mass_kg: float
    gravity_m_s2: float
    contact_load_scale: float
    segment_gravity_scale: float
    longitudinal_load_scale: float
    feedforward_torque_limit_nm: float
    hip_total_torque_limit_nm: float
    knee_total_torque_limit_nm: float


@dataclass(frozen=True)
class LegControllerConfig:
    hip_min_rad: float
    hip_max_rad: float
    knee_min_rad: float
    knee_max_rad: float
    torque_control: LegTorqueControlConfig
    balance: LegBalanceConfig
    task_space: LegTaskSpaceConfig
    load_compensation: LegLoadCompensationConfig


@dataclass(frozen=True)
class BalanceControllerConfig:
    wheel_radius_m: float
    track_width_m: float
    forward_speed_filter_tau_s: float
    balance_actuation_sign: float
    heading_pid: PIDConfig
    yaw_rate_pid: PIDConfig
    yaw_command_filter_tau_s: float
    yaw_rate_deadband_rad_s: float
    yaw_rate_imu_blend: float
    yaw_feedforward_nm_per_rad_s: float
    wheel_torque_limit_nm: float


@dataclass(frozen=True)
class RobotControllerConfig:
    controller_revision: int
    profile_name: str
    contact_phase: ContactPhaseConfig
    motion: LongitudinalFeedbackConfig
    leg: LegControllerConfig
    balance: BalanceControllerConfig
    fallen: FallenSafetyConfig
