"""Durable revision-30 telemetry with posture/LQI/safety diagnostics."""

import csv
import math
import time
from pathlib import Path


class CsvTelemetrySink:
    FIELDS=[
        "episode","wall_elapsed_s","time_s",
        "body_pitch_reference_rad","pitch_rad","pitch_rate_rad_s",
        "attitude_wheel_torque_nm","translation_priority",
        "controller_mode","fall_latch_reason",

        "contact_phase","contact_raw_confidence","contact_confidence",
        "ground_control_blend","landing_blend","imu_accel_norm_m_s2",
        "mean_leg_extension_m","contact_load_scale",

        "raw_encoder_speed_m_s","velocity_measured_m_s",
        "observer_predicted_speed_m_s","observer_innovation_m_s",
        "observer_left_raw_m_s","observer_right_raw_m_s",
        "observer_side_disagreement_m_s","observer_encoder_confidence",
        "observer_imu_forward_accel_m_s2",
        "observer_imu_forward_accel_filtered_m_s2",
        "sim_ground_truth_speed_m_s","speed_estimator_error_m_s",

        "hold_active","braking_active","odometry_s_m","hold_position_s_m",
        "raw_hold_position_error_m","feedback_hold_position_error_m",
        "hold_feedback_blend","hold_velocity_correction_m_s",

        "speed_request_m_s","base_velocity_reference_m_s",
        "reference_accel_m_s2","effective_velocity_reference_m_s",
        "velocity_error_m_s","velocity_accel_p_m_s2","velocity_accel_i_m_s2",
        "raw_desired_longitudinal_accel_m_s2","support_readiness",
        "support_trim_m","desired_longitudinal_accel_m_s2",
        "requested_motion_wheel_torque_nm","common_wheel_torque_nm",
        "requested_common_wheel_torque_nm","lqi_velocity_error_m_s",
        "lqi_velocity_error_integral_m","lqi_integral_torque_nm",
        "lqi_accel_feedforward_torque_nm",
        "wheel_saturated",

        "support_feedforward_axle_shift_m","leg_attitude_axle_shift_m",
        "leg_total_axle_shift_m","measured_axle_shift_m",
        "axle_shift_tracking_error_m",

        "leg_target_x_m","leg_target_z_m","leg_measured_x_m","leg_measured_z_m",
        "leg_x_error_m","leg_z_error_m",

        "requested_hip_rad","profiled_hip_rad","feasible_hip_rad",
        "actual_mean_hip_rad","automatic_knee_rad","requested_knee_bias_rad",
        "posture_target_height_m","posture_limited","posture_limited_reason",
        "hip_soft_margin_rad","hip_hard_margin_rad",
        "knee_soft_margin_rad","knee_hard_margin_rad",

        "left_hip_rad","left_knee_rad","right_hip_rad","right_knee_rad",

        "left_hip_task_torque_nm","left_knee_task_torque_nm",
        "right_hip_task_torque_nm","right_knee_task_torque_nm",
        "left_hip_feedforward_nm","left_knee_feedforward_nm",
        "right_hip_feedforward_nm","right_knee_feedforward_nm",
        "left_hip_soft_stop_torque_nm","left_knee_soft_stop_torque_nm",
        "right_hip_soft_stop_torque_nm","right_knee_soft_stop_torque_nm",

        "left_hip_requested_torque_nm","left_knee_requested_torque_nm",
        "right_hip_requested_torque_nm","right_knee_requested_torque_nm",
        "left_hip_torque_nm","left_knee_torque_nm",
        "right_hip_torque_nm","right_knee_torque_nm",
        "left_hip_torque_utilization","left_knee_torque_utilization",
        "right_hip_torque_utilization","right_knee_torque_utilization",
        "leg_torque_limited",

        "yaw_request_rad_s","yaw_target_rad_s","yaw_measured_rad_s",
        "requested_yaw_torque_nm","applied_yaw_torque_nm","yaw_limited",
        "left_wheel_rad_s","right_wheel_rad_s",
        "left_torque_nm","right_torque_nm",
    ]

    def __init__(self,path,minimum_period_s=0.01):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.period=minimum_period_s
        self.last=float("-inf")
        self.seen=None
        self.ep=0
        self.start=time.perf_counter()
        self.f=self.path.open("w",newline="",encoding="utf-8",buffering=1)
        self.w=csv.writer(self.f)
        self.w.writerow(self.FIELDS)
        self.f.flush()

    def publish(self,*,state,command,debug):
        if self.seen is not None and state.time_s < self.seen-1e-9:
            self.ep+=1
            self.last=float("-inf")
        self.seen=state.time_s

        if state.time_s-self.last < self.period:
            return
        self.last=state.time_s
        d=debug

        # Simulation-only velocity truth. This remains outside the control
        # package so the runtime controller is directly portable to hardware.
        q=state.imu.orientation_wxyz
        w,x,y,z=[float(value) for value in q]
        yaw=math.atan2(
            2.0*(w*z+x*y),
            1.0-2.0*(y*y+z*z),
        )
        vx=float(state.base_motion.linear_velocity_world_m_s[0])
        vy=float(state.base_motion.linear_velocity_world_m_s[1])
        truth_speed=(
            vx*math.cos(yaw)
            + vy*math.sin(yaw)
        )
        estimator_error=(
            d.measured_forward_speed_m_s
            - truth_speed
        )

        row=[
            self.ep,time.perf_counter()-self.start,state.time_s,
            d.body_pitch_reference_rad,d.measured_pitch_rad,
            d.measured_pitch_rate_rad_s,d.attitude_wheel_torque_nm,
            d.translation_priority_scale,
            d.controller_mode,d.fall_latch_reason,

            d.contact_phase,d.contact_raw_confidence,d.contact_confidence,
            d.ground_control_blend,d.landing_blend,d.imu_accel_norm_m_s2,
            d.mean_leg_extension_m,d.contact_load_scale,

            d.raw_encoder_forward_speed_m_s,d.measured_forward_speed_m_s,
            d.observer_predicted_speed_m_s,d.observer_innovation_m_s,
            d.observer_left_raw_m_s,d.observer_right_raw_m_s,
            d.observer_side_disagreement_m_s,d.observer_encoder_confidence,
            d.observer_imu_forward_accel_m_s2,
            d.observer_imu_forward_accel_filtered_m_s2,
            truth_speed,estimator_error,

            int(d.hold_active),int(d.braking_active),d.odometry_s_m,
            d.hold_position_s_m,d.raw_hold_position_error_m,
            d.feedback_hold_position_error_m,d.hold_feedback_blend,
            d.hold_velocity_correction_m_s,

            d.requested_forward_speed_m_s,d.base_velocity_reference_m_s,
            d.reference_accel_m_s2,d.effective_velocity_reference_m_s,
            d.velocity_error_m_s,d.velocity_accel_p_m_s2,
            d.velocity_accel_i_m_s2,d.raw_desired_longitudinal_accel_m_s2,
            d.support_readiness,d.support_trim_m,
            d.desired_longitudinal_accel_m_s2,d.requested_motion_wheel_torque_nm,
            d.common_wheel_torque_nm,d.requested_common_wheel_torque_nm,
            d.lqi_velocity_error_m_s,d.lqi_velocity_error_integral_m,
            d.lqi_integral_torque_nm,d.lqi_accel_feedforward_torque_nm,
            int(d.wheel_saturated),

            d.support_feedforward_axle_shift_m,d.leg_attitude_axle_shift_m,
            d.leg_total_axle_shift_m,d.measured_axle_shift_m,
            d.axle_shift_tracking_error_m,

            d.leg_target_x_m,d.leg_target_z_m,d.leg_measured_x_m,
            d.leg_measured_z_m,d.leg_x_error_m,d.leg_z_error_m,

            d.requested_hip_rad,d.profiled_hip_rad,d.feasible_hip_rad,
            d.actual_mean_hip_rad,d.automatic_knee_rad,d.requested_knee_bias_rad,
            d.posture_target_height_m,int(d.posture_limited),d.posture_limited_reason,
            d.hip_soft_margin_rad,d.hip_hard_margin_rad,
            d.knee_soft_margin_rad,d.knee_hard_margin_rad,

            d.measured_left_hip_rad,d.measured_left_knee_rad,
            d.measured_right_hip_rad,d.measured_right_knee_rad,

            d.left_hip_task_torque_nm,d.left_knee_task_torque_nm,
            d.right_hip_task_torque_nm,d.right_knee_task_torque_nm,
            d.left_hip_feedforward_nm,d.left_knee_feedforward_nm,
            d.right_hip_feedforward_nm,d.right_knee_feedforward_nm,
            d.left_hip_soft_stop_torque_nm,d.left_knee_soft_stop_torque_nm,
            d.right_hip_soft_stop_torque_nm,d.right_knee_soft_stop_torque_nm,

            d.left_hip_requested_torque_nm,d.left_knee_requested_torque_nm,
            d.right_hip_requested_torque_nm,d.right_knee_requested_torque_nm,
            d.left_hip_torque_nm,d.left_knee_torque_nm,
            d.right_hip_torque_nm,d.right_knee_torque_nm,
            d.left_hip_torque_utilization,d.left_knee_torque_utilization,
            d.right_hip_torque_utilization,d.right_knee_torque_utilization,
            int(d.leg_torque_limited),

            d.requested_yaw_rate_rad_s,d.effective_yaw_rate_target_rad_s,
            d.measured_yaw_rate_rad_s,d.requested_differential_yaw_torque_nm,
            d.applied_differential_yaw_torque_nm,int(d.yaw_torque_limited),
            d.left_wheel_joint_speed_rad_s,d.right_wheel_joint_speed_rad_s,
            d.left_motor_torque_nm,d.right_motor_torque_nm,
        ]

        assert len(row)==len(self.FIELDS), (len(row),len(self.FIELDS))
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        if not self.f.closed:
            self.f.flush()
            self.f.close()
