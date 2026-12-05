"""Whole-body controller facade for revision 30."""

from dataclasses import replace
import numpy as np

from steadybot.control.balance_drive import BalanceDriveController
from steadybot.control.contact_phase import ContactPhase, SupportContactObserver
from steadybot.control.forward_velocity_estimator import ForwardVelocityEstimator
from steadybot.control.leg_balance import LegBalanceController
from steadybot.control.leg_task_space import LegTaskSpaceController
from steadybot.control.orientation import quaternion_wxyz_to_rpy
from steadybot.domain.model import ActuatorCommand


class CompositeRobotController:
    def __init__(self, config):
        self._contact = SupportContactObserver(
            config=config.contact_phase,
            upper_link_length_m=config.leg.balance.upper_link_length_m,
            lower_link_length_m=config.leg.balance.lower_link_length_m,
            upper_nominal_angle_rad=config.leg.balance.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=config.leg.balance.knee_nominal_relative_angle_rad,
        )
        self._drive = BalanceDriveController(
            config.balance,
            config.motion,
            config.contact_phase,
        )
        self._est = ForwardVelocityEstimator(
            wheel_radius_m=config.balance.wheel_radius_m,
            upper_link_length_m=config.leg.balance.upper_link_length_m,
            lower_link_length_m=config.leg.balance.lower_link_length_m,
            upper_nominal_angle_rad=config.leg.balance.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=config.leg.balance.knee_nominal_relative_angle_rad,
            config=config.motion.observer,
        )
        self._leg_balance = LegBalanceController(config.leg.balance)
        self._legs = LegTaskSpaceController(config.leg)
        self._contact_config = config.contact_phase
        self._fallen_config = config.fallen
        self._leg_config = config.leg
        self._motion_config = config.motion
        self._fallen = False
        self._fall_dwell_s = 0.0
        self._fall_reason = ""

    def reset(self):
        self._contact.reset()
        self._drive.reset()
        self._est.reset()
        self._leg_balance.reset()
        self._legs.reset()
        self._fallen = False
        self._fall_dwell_s = 0.0
        self._fall_reason = ""

    def _update_fall_latch(self, state, dt):
        roll, pitch, _ = quaternion_wxyz_to_rpy(state.imu.orientation_wxyz)
        over_pitch = abs(float(pitch)) > self._fallen_config.enter_pitch_rad
        over_roll = abs(float(roll)) > self._fallen_config.enter_roll_rad
        if over_pitch or over_roll:
            self._fall_dwell_s += max(0.0, float(dt))
            if self._fall_dwell_s >= self._fallen_config.enter_dwell_s:
                self._fallen = True
                self._fall_reason = "pitch" if over_pitch else "roll"
        else:
            self._fall_dwell_s = 0.0

    def _fallen_leg_torque(self, q, qd, soft_min, soft_max):
        c = self._leg_config.task_space
        tau = -self._fallen_config.leg_damping_nm_per_rad_s*float(qd)
        if q > soft_max:
            tau += -c.soft_stop_stiffness_nm_rad*(q-soft_max)
        elif q < soft_min:
            tau += -c.soft_stop_stiffness_nm_rad*(q-soft_min)
        lim = self._fallen_config.leg_torque_limit_nm
        return float(np.clip(tau, -lim, +lim))

    def update(self, *, command, state, dt):
        self._update_fall_latch(state, dt)
        contact = self._contact.update(state=state, dt=dt)

        est = self._est.update(
            state=state,
            encoder_contact_blend=contact.ground_control_blend,
            dt=dt,
        )

        measured_support = self._leg_balance.measure_axle_shift_m(state)
        mean_hip = 0.5*(state.left.hip.position_rad+state.right.hip.position_rad)
        mean_knee = 0.5*(state.left.knee.position_rad+state.right.knee.position_rad)
        posture_reconfiguration = bool(
            abs(float(command.hip_target_rad)-mean_hip) > np.deg2rad(1.0)
            or abs(float(command.knee_target_rad)) > np.deg2rad(0.5)
        )
        wait_for_drive_posture = bool(
            abs(command.forward_speed_m_s) > self._motion_config.profile.command_deadband_m_s
            and mean_hip > np.deg2rad(17.0)
        )

        (left_wheel, right_wheel, support_feedforward,
         applied_accel, debug) = self._drive.update(
            desired_speed_m_s=(0.0 if wait_for_drive_posture else command.forward_speed_m_s),
            desired_yaw_rate_rad_s=command.yaw_rate_rad_s,
            measured_forward_speed_m_s=est.filtered_m_s,
            raw_encoder_speed_m_s=est.raw_m_s,
            measured_axle_shift_m=measured_support,
            mean_hip_rad=mean_hip,
            mean_knee_rad=mean_knee,
            posture_reconfiguration=posture_reconfiguration,
            ground_control_blend=contact.ground_control_blend,
            airborne_mode=(contact.phase is ContactPhase.AIRBORNE),
            state=state,
            dt=dt,
        )

        leg_target = self._leg_balance.update(
            support_feedforward_axle_shift_m=support_feedforward,
            ground_control_blend=contact.ground_control_blend,
            state=state,
            dt=dt,
        )

        flight_retract = (
            self._contact_config.flight_retract_m
            * (1.0-contact.ground_control_blend)
        )
        landing_damping_scale = (
            1.0
            + (self._contact_config.landing_vertical_damping_scale-1.0)
            * contact.landing_blend
        )

        legs = self._legs.update(
            support_shift_m=leg_target.total_axle_shift_m,
            manual_hip_offset_rad=command.hip_target_rad,
            manual_knee_offset_rad=command.knee_target_rad,
            longitudinal_accel_m_s2=applied_accel,
            contact_load_scale=contact.contact_load_scale,
            flight_retract_m=flight_retract,
            landing_vertical_damping_scale=landing_damping_scale,
            dynamic_hip_max_rad=(
                np.deg2rad(16.0)
                if (abs(command.forward_speed_m_s) > self._motion_config.profile.command_deadband_m_s
                    or debug.braking_active or abs(est.filtered_m_s) > 0.05)
                else self._leg_config.task_space.hip_soft_max_rad
            ),
            state=state,
            dt=dt,
        )

        torque_limited = legs.left.torque_limited or legs.right.torque_limited
        ts = self._leg_config.task_space

        debug = replace(
            debug,
            leg_attitude_axle_shift_m=leg_target.attitude_axle_shift_m,
            leg_total_axle_shift_m=leg_target.total_axle_shift_m,
            measured_axle_shift_m=leg_target.measured_axle_shift_m,
            axle_shift_tracking_error_m=leg_target.axle_shift_tracking_error_m,
            neutral_axle_x_m=leg_target.neutral_axle_x_m,
            neutral_axle_z_m=leg_target.neutral_axle_z_m,
            target_axle_x_m=leg_target.target_axle_x_m,
            target_axle_z_m=legs.target_z_m,

            final_hip_target_rad=command.hip_target_rad,
            final_knee_target_rad=command.knee_target_rad,
            measured_left_hip_rad=state.left.hip.position_rad,
            measured_left_knee_rad=state.left.knee.position_rad,
            measured_right_hip_rad=state.right.hip.position_rad,
            measured_right_knee_rad=state.right.knee.position_rad,
            hip_tracking_error_rad=command.hip_target_rad-mean_hip,
            knee_tracking_error_rad=command.knee_target_rad-mean_knee,

            left_hip_pd_nm=legs.left.hip_task_nm,
            left_knee_pd_nm=legs.left.knee_task_nm,
            right_hip_pd_nm=legs.right.hip_task_nm,
            right_knee_pd_nm=legs.right.knee_task_nm,
            left_hip_feedforward_nm=legs.left.hip_ff_nm,
            left_knee_feedforward_nm=legs.left.knee_ff_nm,
            right_hip_feedforward_nm=legs.right.hip_ff_nm,
            right_knee_feedforward_nm=legs.right.knee_ff_nm,

            left_hip_requested_torque_nm=legs.left.hip_requested_nm,
            left_knee_requested_torque_nm=legs.left.knee_requested_nm,
            right_hip_requested_torque_nm=legs.right.hip_requested_nm,
            right_knee_requested_torque_nm=legs.right.knee_requested_nm,
            left_hip_torque_utilization=legs.left.hip_utilization,
            left_knee_torque_utilization=legs.left.knee_utilization,
            right_hip_torque_utilization=legs.right.hip_utilization,
            right_knee_torque_utilization=legs.right.knee_utilization,
            leg_torque_limited=torque_limited,
            left_hip_torque_nm=legs.left.hip_nm,
            left_knee_torque_nm=legs.left.knee_nm,
            right_hip_torque_nm=legs.right.hip_nm,
            right_knee_torque_nm=legs.right.knee_nm,
            leg_target_saturated=False,

            requested_hip_rad=legs.posture.requested_hip_rad,
            profiled_hip_rad=legs.posture.profiled_hip_rad,
            feasible_hip_rad=legs.posture.feasible_hip_rad,
            actual_mean_hip_rad=mean_hip,
            automatic_knee_rad=legs.posture.auto_knee_rad,
            requested_knee_bias_rad=command.knee_target_rad,
            posture_target_height_m=legs.posture.target_z_m,
            posture_limited=legs.posture.limited,
            posture_limited_reason=legs.posture.limited_reason,
            hip_soft_margin_rad=min(
                mean_hip-ts.hip_soft_min_rad,
                ts.hip_soft_max_rad-mean_hip,
            ),
            hip_hard_margin_rad=min(
                mean_hip-self._leg_config.hip_min_rad,
                self._leg_config.hip_max_rad-mean_hip,
            ),
            knee_soft_margin_rad=min(
                mean_knee-ts.knee_soft_min_rad,
                ts.knee_soft_max_rad-mean_knee,
            ),
            knee_hard_margin_rad=min(
                mean_knee-self._leg_config.knee_min_rad,
                self._leg_config.knee_max_rad-mean_knee,
            ),

            observer_predicted_speed_m_s=est.predicted_m_s,
            observer_innovation_m_s=est.innovation_m_s,
            observer_left_raw_m_s=est.left_raw_m_s,
            observer_right_raw_m_s=est.right_raw_m_s,
            observer_side_disagreement_m_s=est.side_disagreement_m_s,
            observer_encoder_confidence=est.encoder_confidence,
            observer_imu_forward_accel_m_s2=est.imu_forward_accel_m_s2,
            observer_imu_forward_accel_filtered_m_s2=est.imu_forward_accel_filtered_m_s2,

            leg_target_x_m=legs.target_x_m,
            leg_target_z_m=legs.target_z_m,
            leg_measured_x_m=legs.mean_x_m,
            leg_measured_z_m=legs.mean_z_m,
            leg_x_error_m=legs.mean_x_error_m,
            leg_z_error_m=legs.mean_z_error_m,
            left_hip_task_torque_nm=legs.left.hip_task_nm,
            left_knee_task_torque_nm=legs.left.knee_task_nm,
            right_hip_task_torque_nm=legs.right.hip_task_nm,
            right_knee_task_torque_nm=legs.right.knee_task_nm,
            left_hip_soft_stop_torque_nm=legs.left.hip_soft_stop_nm,
            left_knee_soft_stop_torque_nm=legs.left.knee_soft_stop_nm,
            right_hip_soft_stop_torque_nm=legs.right.hip_soft_stop_nm,
            right_knee_soft_stop_torque_nm=legs.right.knee_soft_stop_nm,

            contact_phase=contact.phase.value,
            contact_raw_confidence=contact.raw_confidence,
            contact_confidence=contact.filtered_confidence,
            ground_control_blend=contact.ground_control_blend,
            landing_blend=contact.landing_blend,
            imu_accel_norm_m_s2=contact.imu_accel_norm_m_s2,
            mean_leg_extension_m=contact.mean_leg_extension_m,
            contact_load_scale=contact.contact_load_scale,
        )

        actuator = ActuatorCommand(
                left_hip_nm=legs.left.hip_nm,
                left_knee_nm=legs.left.knee_nm,
                left_wheel_nm=left_wheel,
                right_hip_nm=legs.right.hip_nm,
                right_knee_nm=legs.right.knee_nm,
                right_wheel_nm=right_wheel,
            )

        if self._fallen:
            actuator = ActuatorCommand(
                left_hip_nm=self._fallen_leg_torque(
                    state.left.hip.position_rad,
                    state.left.hip.velocity_rad_s,
                    ts.hip_soft_min_rad,
                    ts.hip_soft_max_rad,
                ),
                left_knee_nm=self._fallen_leg_torque(
                    state.left.knee.position_rad,
                    state.left.knee.velocity_rad_s,
                    ts.knee_soft_min_rad,
                    ts.knee_soft_max_rad,
                ),
                left_wheel_nm=0.0,
                right_hip_nm=self._fallen_leg_torque(
                    state.right.hip.position_rad,
                    state.right.hip.velocity_rad_s,
                    ts.hip_soft_min_rad,
                    ts.hip_soft_max_rad,
                ),
                right_knee_nm=self._fallen_leg_torque(
                    state.right.knee.position_rad,
                    state.right.knee.velocity_rad_s,
                    ts.knee_soft_min_rad,
                    ts.knee_soft_max_rad,
                ),
                right_wheel_nm=0.0,
            )
            debug = replace(
                debug,
                controller_mode="FALLEN",
                fall_latch_reason=self._fall_reason,
                common_wheel_torque_nm=0.0,
                left_motor_torque_nm=0.0,
                right_motor_torque_nm=0.0,
                left_hip_torque_nm=actuator.left_hip_nm,
                left_knee_torque_nm=actuator.left_knee_nm,
                right_hip_torque_nm=actuator.right_hip_nm,
                right_knee_torque_nm=actuator.right_knee_nm,
            )
        else:
            debug = replace(debug, controller_mode="ACTIVE")

        return actuator, debug
