"""Library-independent robot state and revision-30 diagnostics."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class JointState:
    position_rad: float
    velocity_rad_s: float

@dataclass(frozen=True)
class LegState:
    hip: JointState
    knee: JointState
    wheel: JointState
    hip_roll: JointState | None = None

@dataclass(frozen=True)
class ImuState:
    gyro_rad_s: np.ndarray
    accel_m_s2: np.ndarray
    orientation_wxyz: np.ndarray

@dataclass(frozen=True)
class BaseMotionState:
    # In simulation these are ground-truth diagnostics.  The v23 controller
    # does NOT use them for longitudinal feedback; hardware can omit/replace
    # them with estimator diagnostics without changing controller equations.
    position_world_m: np.ndarray
    linear_velocity_world_m_s: np.ndarray

@dataclass(frozen=True)
class RuntimeRobotState:
    """Only measurements that will exist on the physical robot."""
    time_s: float
    left: LegState
    right: LegState
    imu: ImuState

@dataclass(frozen=True)
class RobotState:
    """Simulation sample: portable sensors plus offline validation truth."""
    time_s: float
    left: LegState
    right: LegState
    imu: ImuState
    base_motion: BaseMotionState

    @property
    def runtime(self) -> RuntimeRobotState:
        return RuntimeRobotState(
            time_s=self.time_s,
            left=self.left,
            right=self.right,
            imu=self.imu,
        )

@dataclass(frozen=True)
class UserCommand:
    forward_speed_m_s: float = 0.0
    yaw_rate_rad_s: float = 0.0
    hip_target_rad: float = 0.0
    knee_target_rad: float = 0.0

@dataclass(frozen=True)
class ActuatorCommand:
    left_hip_nm: float
    left_knee_nm: float
    left_wheel_nm: float
    right_hip_nm: float
    right_knee_nm: float
    right_wheel_nm: float
    hip_roll_common_nm: float = 0.0

@dataclass(frozen=True)
class ControllerDebug:
    body_pitch_reference_rad: float
    measured_pitch_rad: float
    pitch_error_rad: float
    measured_pitch_rate_rad_s: float
    attitude_wheel_torque_nm: float
    translation_priority_scale: float

    # Real-robot-transferable longitudinal state estimate.
    raw_encoder_forward_speed_m_s: float
    measured_forward_speed_m_s: float
    sim_ground_truth_forward_speed_m_s: float
    speed_estimator_error_m_s: float

    odometry_s_m: float
    hold_position_s_m: float
    hold_active: bool
    braking_active: bool
    raw_hold_position_error_m: float
    feedback_hold_position_error_m: float
    hold_feedback_blend: float
    hold_velocity_correction_m_s: float

    requested_forward_speed_m_s: float
    base_velocity_reference_m_s: float
    reference_accel_m_s2: float
    effective_velocity_reference_m_s: float
    velocity_error_m_s: float
    velocity_accel_p_m_s2: float
    velocity_accel_i_m_s2: float
    raw_desired_longitudinal_accel_m_s2: float
    support_readiness: float
    support_trim_m: float
    desired_longitudinal_accel_m_s2: float

    requested_motion_wheel_torque_nm: float
    common_wheel_torque_nm: float
    wheel_saturated: bool

    support_feedforward_axle_shift_m: float
    leg_attitude_axle_shift_m: float
    leg_total_axle_shift_m: float
    measured_axle_shift_m: float
    axle_shift_tracking_error_m: float

    neutral_axle_x_m: float
    neutral_axle_z_m: float
    target_axle_x_m: float
    target_axle_z_m: float

    final_hip_target_rad: float
    final_knee_target_rad: float
    measured_left_hip_rad: float
    measured_left_knee_rad: float
    measured_right_hip_rad: float
    measured_right_knee_rad: float
    hip_tracking_error_rad: float
    knee_tracking_error_rad: float

    left_hip_pd_nm: float
    left_knee_pd_nm: float
    right_hip_pd_nm: float
    right_knee_pd_nm: float
    left_hip_feedforward_nm: float
    left_knee_feedforward_nm: float
    right_hip_feedforward_nm: float
    right_knee_feedforward_nm: float
    left_hip_requested_torque_nm: float
    left_knee_requested_torque_nm: float
    right_hip_requested_torque_nm: float
    right_knee_requested_torque_nm: float
    left_hip_torque_utilization: float
    left_knee_torque_utilization: float
    right_hip_torque_utilization: float
    right_knee_torque_utilization: float
    leg_torque_limited: bool
    left_hip_torque_nm: float
    left_knee_torque_nm: float
    right_hip_torque_nm: float
    right_knee_torque_nm: float
    leg_target_saturated: bool

    measured_heading_rad: float
    target_heading_rad: float
    requested_yaw_rate_rad_s: float
    effective_yaw_rate_target_rad_s: float
    measured_yaw_rate_rad_s: float
    requested_differential_yaw_torque_nm: float
    applied_differential_yaw_torque_nm: float
    yaw_torque_limited: bool

    left_wheel_joint_speed_rad_s: float
    right_wheel_joint_speed_rad_s: float
    left_motor_torque_nm: float
    right_motor_torque_nm: float

    # v28 contact-gated IMU/wheel velocity observer.
    observer_predicted_speed_m_s: float = 0.0
    observer_innovation_m_s: float = 0.0
    observer_left_raw_m_s: float = 0.0
    observer_right_raw_m_s: float = 0.0
    observer_side_disagreement_m_s: float = 0.0
    observer_encoder_confidence: float = 1.0
    observer_imu_forward_accel_m_s2: float = 0.0
    observer_imu_forward_accel_filtered_m_s2: float = 0.0

    # Hybrid ground/contact state.
    contact_phase: str = "GROUND"
    contact_raw_confidence: float = 1.0
    contact_confidence: float = 1.0
    ground_control_blend: float = 1.0
    landing_blend: float = 0.0
    imu_accel_norm_m_s2: float = 9.81
    mean_leg_extension_m: float = 0.0
    contact_load_scale: float = 1.0

    # v28 Cartesian suspension diagnostics.
    leg_target_x_m: float = 0.0
    leg_target_z_m: float = 0.0
    leg_measured_x_m: float = 0.0
    leg_measured_z_m: float = 0.0
    leg_x_error_m: float = 0.0
    leg_z_error_m: float = 0.0
    left_hip_task_torque_nm: float = 0.0
    left_knee_task_torque_nm: float = 0.0
    right_hip_task_torque_nm: float = 0.0
    right_knee_task_torque_nm: float = 0.0
    left_hip_soft_stop_torque_nm: float = 0.0
    left_knee_soft_stop_torque_nm: float = 0.0
    right_hip_soft_stop_torque_nm: float = 0.0
    right_knee_soft_stop_torque_nm: float = 0.0

    controller_mode: str = "ACTIVE"
    fall_latch_reason: str = ""
    lqi_velocity_error_m_s: float = 0.0
    lqi_velocity_error_integral_m: float = 0.0
    lqi_integral_torque_nm: float = 0.0
    lqi_accel_feedforward_torque_nm: float = 0.0
    requested_common_wheel_torque_nm: float = 0.0

    requested_hip_rad: float = 0.0
    profiled_hip_rad: float = 0.0
    feasible_hip_rad: float = 0.0
    actual_mean_hip_rad: float = 0.0
    automatic_knee_rad: float = 0.0
    requested_knee_bias_rad: float = 0.0
    posture_target_height_m: float = 0.0
    posture_limited: bool = False
    posture_limited_reason: str = ""
    hip_soft_margin_rad: float = 0.0
    hip_hard_margin_rad: float = 0.0
    knee_soft_margin_rad: float = 0.0
    knee_hard_margin_rad: float = 0.0
