"""Model-LQI ground and phase-aware air wheel control for revision 29.

The key causal order is:

    velocity/trajectory -> raw desired acceleration
                        -> physical support target

    constant disturbance estimate -> compliant support shift

Ground pitch, pitch-rate, velocity and integrated velocity error are one
coupled feedback law.  The old multiplicative support-readiness gate is gone.
"""

from __future__ import annotations
import math
import numpy as np

from steadybot.control.longitudinal_reference import (
    LongitudinalReferenceController,
)
from steadybot.control.orientation import (
    quaternion_wxyz_to_rpy,
    wrap_angle_rad,
)
from steadybot.control.pid import PIDController
from steadybot.control.sagittal_lqi import SagittalLQIController
from steadybot.domain.model import (
    ControllerDebug,
    RobotState,
)


class BalanceDriveController:
    BODY_PITCH_REFERENCE_RAD = 0.0

    def __init__(
        self,
        balance_config,
        motion_config,
        contact_config,
    ):
        self._config = balance_config
        self._motion = motion_config
        self._contact = contact_config

        self._reference = (
            LongitudinalReferenceController(
                motion_config.profile
            )
        )

        self._air_pitch_pid = PIDController(
            contact_config.airborne_pitch_pid
        )
        self._heading_pid = PIDController(
            balance_config.heading_pid
        )
        self._yaw_rate_pid = PIDController(
            balance_config.yaw_rate_pid
        )

        self._lqi = None

        self._filtered_yaw = None
        self._target_heading = None
        self._disturbance_nm = 0.0
        self._disturbance_dwell_s = 0.0

    def reset(self):
        self._reference.reset()
        if self._lqi is not None:
            self._lqi.reset()
        self._air_pitch_pid.reset()
        self._heading_pid.reset()
        self._yaw_rate_pid.reset()

        self._filtered_yaw = None
        self._target_heading = None
        self._disturbance_nm = 0.0
        self._disturbance_dwell_s = 0.0

    @staticmethod
    def _fade(value, full, zero):
        value = abs(float(value))
        full = max(
            0.0,
            float(full),
        )
        zero = max(
            full + 1e-9,
            float(zero),
        )

        if value <= full:
            return 1.0

        if value >= zero:
            return 0.0

        return float(
            1.0
            - (
                value - full
            ) / (
                zero - full
            )
        )

    @staticmethod
    def _low_pass(
        previous,
        value,
        tau,
        dt,
    ):
        if previous is None:
            return float(value)

        tau = max(
            float(tau),
            1e-6,
        )

        alpha = (
            tau
            / (tau + dt)
        )

        return float(
            alpha * previous
            + (1.0 - alpha) * value
        )

    def _priority(
        self,
        pitch,
        rate,
    ):
        return float(
            min(
                self._fade(
                    pitch,
                    self._motion.translation_full_gain_pitch_rad,
                    self._motion.translation_zero_gain_pitch_rad,
                ),
                self._fade(
                    rate,
                    self._motion.translation_full_gain_pitch_rate_rad_s,
                    self._motion.translation_zero_gain_pitch_rate_rad_s,
                ),
            )
        )

    def _yaw_rate(
        self,
        state,
        wl,
        wr,
    ):
        imu = float(
            state.imu.gyro_rad_s[2]
        )

        kin = (
            self._config.wheel_radius_m
            * (wr - wl)
            / max(
                self._config.track_width_m,
                1e-9,
            )
        )

        blend = float(
            np.clip(
                self._config.yaw_rate_imu_blend,
                0.0,
                1.0,
            )
        )

        return float(
            blend * imu
            + (1.0 - blend) * kin
        )

    def _yaw(
        self,
        requested,
        heading,
        rate,
        priority,
        dt,
    ):
        if self._target_heading is None:
            self._target_heading = heading

        requested = (
            0.0
            if abs(requested)
            < self._config.yaw_rate_deadband_rad_s
            else float(requested)
        )

        filtered = self._low_pass(
            self._filtered_yaw,
            requested,
            self._config.yaw_command_filter_tau_s,
            dt,
        )
        self._filtered_yaw = filtered

        if priority <= 1e-12:
            self._target_heading = heading
            self._heading_pid.reset()
            self._yaw_rate_pid.reset()

            return (
                heading,
                0.0,
                0.0,
            )

        self._target_heading = wrap_angle_rad(
            self._target_heading
            + filtered * dt
        )

        heading_error = wrap_angle_rad(
            self._target_heading
            - heading
        )

        heading_rate = (
            self._heading_pid.update(
                target=0.0,
                measurement=-heading_error,
                dt=dt,
                gain_scale=priority,
            )
        )

        target = (
            filtered
            + heading_rate
        )

        torque = (
            self._config.yaw_feedforward_nm_per_rad_s
            * target
            * priority
            + self._yaw_rate_pid.update(
                target=target,
                measurement=rate,
                dt=dt,
                gain_scale=priority,
            )
        )

        return (
            float(self._target_heading),
            float(target),
            float(torque),
        )

    def update(
        self,
        *,
        desired_speed_m_s,
        desired_yaw_rate_rad_s,
        measured_forward_speed_m_s,
        raw_encoder_speed_m_s,
        measured_axle_shift_m,
        mean_hip_rad=0.0,
        mean_knee_rad=0.0,
        posture_reconfiguration=False,
        ground_control_blend,
        airborne_mode,
        state: RobotState,
        dt,
    ):
        _, pitch, heading = (
            quaternion_wxyz_to_rpy(
                state.imu.orientation_wxyz
            )
        )

        pitch_rate = float(
            state.imu.gyro_rad_s[1]
        )
        speed = float(
            measured_forward_speed_m_s
        )

        ref = self._reference.update(
            user_speed_m_s=desired_speed_m_s,
            measured_speed_m_s=speed,
            suspend_hold_feedback=posture_reconfiguration,
            dt=dt,
        )

        ground_control_blend=float(np.clip(ground_control_blend,0.0,1.0))

        priority = (
            self._priority(
                pitch,
                pitch_rate,
            )
            * ground_control_blend
        )

        # Ground balancing and longitudinal motion are one state-feedback
        # law.  Speed never changes the upright pitch reference.
        if self._lqi is None:
            self._lqi = SagittalLQIController(self._motion.lqi, dt_s=dt)

        limit = self._config.wheel_torque_limit_nm
        lqi_reference_velocity = float(ref.effective_velocity_reference_m_s)
        if ref.braking_active:
            damping_blend = float(np.clip(
                (abs(speed)-0.20)/max(
                    self._motion.lqi.brake_damping_full_speed_m_s-0.20, 1e-9
                ),
                0.0, 1.0,
            ))
            damping_ratio = (
                self._motion.lqi.brake_velocity_damping_ratio_low_speed
                + damping_blend*(
                    self._motion.lqi.brake_velocity_damping_ratio
                    - self._motion.lqi.brake_velocity_damping_ratio_low_speed
                )
            )
            lqi_reference_velocity -= (
                damping_ratio*speed
            )

        lqi = self._lqi.update(
            pitch_rad=pitch,
            pitch_rate_rad_s=pitch_rate,
            measured_velocity_m_s=speed,
            reference_velocity_m_s=lqi_reference_velocity,
            reference_accel_m_s2=ref.reference_accel_m_s2,
            ground_blend=ground_control_blend,
            torque_limit_nm=limit,
            hold_active=ref.hold_active,
            braking_active=ref.braking_active,
            dt=dt,
            hip_rad=mean_hip_rad,
            knee_rad=mean_knee_rad,
            integration_enabled=not posture_reconfiguration,
        )

        disturbance_steady = (
            ref.hold_active and ground_control_blend > 0.75
            and abs(speed) < 0.03 and abs(pitch_rate) < 0.10
        )
        if disturbance_steady:
            self._disturbance_dwell_s += max(float(dt), 0.0)
        else:
            self._disturbance_dwell_s = 0.0
        if self._disturbance_dwell_s >= self._motion.lqi.disturbance_estimator_dwell_s:
            tau = max(self._motion.lqi.disturbance_estimator_tau_s, 1e-6)
            alpha = tau/(tau+max(float(dt), 0.0))
            self._disturbance_nm = float(
                alpha*self._disturbance_nm
                + (1.0-alpha)*lqi.common_torque_nm
            )

        # Flight remains a separate reaction-wheel problem.
        air_pitch_output = (
            self._air_pitch_pid.update(
                target=0.0,
                measurement=pitch,
                measurement_rate=pitch_rate,
                dt=dt,
                gain_scale=1.0,
            )
        )

        mean_wheel_speed = 0.5*(
            abs(float(state.left.wheel.velocity_rad_s))
            + abs(float(state.right.wheel.velocity_rad_s))
        )
        air_speed_authority = self._fade(
            mean_wheel_speed,
            self._contact.airborne_wheel_speed_soft_rad_s,
            self._contact.airborne_wheel_speed_hard_rad_s,
        )
        air_attitude_torque = float(
            self._config.balance_actuation_sign
            * (-air_pitch_output)
            * air_speed_authority
        )

        attitude_torque = float(
            ground_control_blend*lqi.attitude_torque_nm
            + (1.0-ground_control_blend)*air_attitude_torque
        )
        motion_torque = float(
            ground_control_blend*lqi.longitudinal_torque_nm
        )
        raw_accel = float(ref.reference_accel_m_s2*priority)

        # Pre-position the compliant legs from the requested physical
        # acceleration and from the learned constant disturbance (e.g. slope).
        physical_support = float(
            self._motion.support_shift_actuation_sign
            * (-lqi.posture_com_height_m)
            * raw_accel
            / max(
                self._motion.gravity_m_s2,
                1e-9,
            )
            * self._motion.support_model_scale
        )

        # Convert the matched per-wheel disturbance torque into the same ZMP
        # displacement produced by its equivalent axle force.  This is the
        # physical v30 replacement for the fitted m/Nm constant.
        disturbance_support = float(
            -2.0*lqi.posture_com_height_m*self._disturbance_nm
            / max(
                self._motion.total_mass_kg*self._motion.wheel_radius_m
                * self._motion.gravity_m_s2,
                1e-9,
            )
        )
        support_target = float(
            (physical_support + disturbance_support)
            * ground_control_blend
        )
        readiness = 1.0
        trim = disturbance_support
        applied_accel = raw_accel*ground_control_blend
        p_accel = 0.0
        i_accel = 0.0

        requested_common = float(
            ground_control_blend*lqi.requested_common_torque_nm
            +(1.0-ground_control_blend)*air_attitude_torque
        )
        common = float(np.clip(
            ground_control_blend*lqi.common_torque_nm
            +(1.0-ground_control_blend)*air_attitude_torque,
            -limit,+limit,
        ))
        saturated = bool(lqi.saturated or abs(common-requested_common)>1e-12)

        # ---------------------------------------------------------------
        # Yaw receives only remaining wheel authority.
        # ---------------------------------------------------------------
        wl = float(
            state.left.wheel.velocity_rad_s
        )
        wr = float(
            state.right.wheel.velocity_rad_s
        )

        yaw_rate = self._yaw_rate(
            state,
            wl,
            wr,
        )

        (
            target_heading,
            target_yaw,
            requested_diff,
        ) = self._yaw(
            desired_yaw_rate_rad_s,
            heading,
            yaw_rate,
            priority,
            dt,
        )

        yaw_margin = max(
            0.0,
            limit - abs(common),
        )

        diff = float(
            np.clip(
                requested_diff,
                -yaw_margin,
                +yaw_margin,
            )
        )

        yaw_limited = (
            abs(
                diff - requested_diff
            )
            > 1e-12
        )

        left = (
            common - diff
        )
        right = (
            common + diff
        )

        debug = ControllerDebug(
            body_pitch_reference_rad=0.0,
            measured_pitch_rad=float(pitch),
            pitch_error_rad=float(-pitch),
            measured_pitch_rate_rad_s=float(
                pitch_rate
            ),
            attitude_wheel_torque_nm=float(
                attitude_torque
            ),
            translation_priority_scale=float(
                priority
            ),

            raw_encoder_forward_speed_m_s=float(
                raw_encoder_speed_m_s
            ),
            measured_forward_speed_m_s=float(
                speed
            ),
            # Simulation truth is deliberately unavailable inside the
            # controller. Infrastructure telemetry and offline tuning compute
            # these two diagnostic values from RobotState.base_motion.
            sim_ground_truth_forward_speed_m_s=float("nan"),
            speed_estimator_error_m_s=float("nan"),

            odometry_s_m=float(
                ref.odometry_s_m
            ),
            hold_position_s_m=float(
                ref.hold_position_s_m
            ),
            hold_active=bool(
                ref.hold_active
            ),
            braking_active=bool(
                ref.braking_active
            ),
            raw_hold_position_error_m=float(
                ref.raw_hold_position_error_m
            ),
            feedback_hold_position_error_m=float(
                ref.feedback_hold_position_error_m
            ),
            hold_feedback_blend=float(
                ref.hold_feedback_blend
            ),
            hold_velocity_correction_m_s=float(
                ref.hold_velocity_correction_m_s
            ),

            requested_forward_speed_m_s=float(
                desired_speed_m_s
            ),
            base_velocity_reference_m_s=float(
                ref.base_velocity_reference_m_s
            ),
            reference_accel_m_s2=float(
                ref.reference_accel_m_s2
            ),
            effective_velocity_reference_m_s=float(
                ref.effective_velocity_reference_m_s
            ),
            velocity_error_m_s=float(
                ref.velocity_error_m_s
            ),
            velocity_accel_p_m_s2=float(
                p_accel
            ),
            velocity_accel_i_m_s2=float(
                i_accel
            ),

            raw_desired_longitudinal_accel_m_s2=float(
                raw_accel
            ),
            support_readiness=float(
                readiness
            ),
            support_trim_m=float(
                trim
            ),
            desired_longitudinal_accel_m_s2=float(
                applied_accel
            ),

            requested_motion_wheel_torque_nm=float(
                motion_torque
            ),
            common_wheel_torque_nm=float(
                common
            ),
            wheel_saturated=bool(
                saturated
            ),
            lqi_velocity_error_m_s=float(lqi.velocity_error_m_s),
            lqi_velocity_error_integral_m=float(
                lqi.velocity_error_integral_m
            ),
            lqi_integral_torque_nm=float(lqi.integral_torque_nm),
            lqi_accel_feedforward_torque_nm=float(
                lqi.accel_feedforward_torque_nm
            ),
            requested_common_wheel_torque_nm=float(requested_common),

            support_feedforward_axle_shift_m=float(
                support_target
            ),

            leg_attitude_axle_shift_m=0.0,
            leg_total_axle_shift_m=0.0,
            measured_axle_shift_m=float(
                measured_axle_shift_m
            ),
            axle_shift_tracking_error_m=0.0,

            neutral_axle_x_m=0.0,
            neutral_axle_z_m=0.0,
            target_axle_x_m=0.0,
            target_axle_z_m=0.0,

            final_hip_target_rad=0.0,
            final_knee_target_rad=0.0,

            measured_left_hip_rad=0.0,
            measured_left_knee_rad=0.0,
            measured_right_hip_rad=0.0,
            measured_right_knee_rad=0.0,

            hip_tracking_error_rad=0.0,
            knee_tracking_error_rad=0.0,

            left_hip_pd_nm=0.0,
            left_knee_pd_nm=0.0,
            right_hip_pd_nm=0.0,
            right_knee_pd_nm=0.0,

            left_hip_feedforward_nm=0.0,
            left_knee_feedforward_nm=0.0,
            right_hip_feedforward_nm=0.0,
            right_knee_feedforward_nm=0.0,

            left_hip_requested_torque_nm=0.0,
            left_knee_requested_torque_nm=0.0,
            right_hip_requested_torque_nm=0.0,
            right_knee_requested_torque_nm=0.0,
            left_hip_torque_utilization=0.0,
            left_knee_torque_utilization=0.0,
            right_hip_torque_utilization=0.0,
            right_knee_torque_utilization=0.0,
            leg_torque_limited=False,

            left_hip_torque_nm=0.0,
            left_knee_torque_nm=0.0,
            right_hip_torque_nm=0.0,
            right_knee_torque_nm=0.0,
            leg_target_saturated=False,

            measured_heading_rad=float(
                heading
            ),
            target_heading_rad=float(
                target_heading
            ),
            requested_yaw_rate_rad_s=float(
                desired_yaw_rate_rad_s
            ),
            effective_yaw_rate_target_rad_s=float(
                target_yaw
            ),
            measured_yaw_rate_rad_s=float(
                yaw_rate
            ),

            requested_differential_yaw_torque_nm=float(
                requested_diff
            ),
            applied_differential_yaw_torque_nm=float(
                diff
            ),
            yaw_torque_limited=bool(
                yaw_limited
            ),

            left_wheel_joint_speed_rad_s=float(
                wl
            ),
            right_wheel_joint_speed_rad_s=float(
                wr
            ),
            left_motor_torque_nm=float(
                left
            ),
            right_motor_torque_nm=float(
                right
            ),
        )

        return (
            float(left),
            float(right),
            float(support_target),
            float(applied_accel),
            debug,
        )
