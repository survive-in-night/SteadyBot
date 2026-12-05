"""Contact-phase-aware Cartesian leg suspension for revision 30.

Automatic support is no longer an angle-position servo.

For each leg:

    e_x, x_dot -> virtual horizontal force
    e_z, z_dot -> virtual vertical spring/damper
                         |
                         v
                     J^T F
                         +
             model load feed-forward
                         +
                joint viscous damping
                         +
                 software soft stops
                         |
                         v
                 torque envelope

This gives low stiffness with useful damping and lets the leg absorb a ramp
impact vertically instead of rigidly chasing an IK angle pair.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from steadybot.control.joint_torque import JointTorqueController
from steadybot.control.leg_kinematics import TwoLinkLegKinematics
from steadybot.control.leg_load_feedforward import LegLoadFeedforward
from steadybot.control.leg_posture import ConstrainedLegPosture, PostureTarget
from steadybot.control.orientation import quaternion_wxyz_to_rpy
from steadybot.domain.model import RobotState


@dataclass(frozen=True)
class OneLegTaskResult:
    hip_nm: float
    knee_nm: float
    hip_requested_nm: float
    knee_requested_nm: float
    hip_task_nm: float
    knee_task_nm: float
    hip_ff_nm: float
    knee_ff_nm: float
    hip_soft_stop_nm: float
    knee_soft_stop_nm: float
    hip_utilization: float
    knee_utilization: float
    torque_limited: bool
    x_m: float
    z_m: float
    x_velocity_m_s: float
    z_velocity_m_s: float
    x_error_m: float
    z_error_m: float


@dataclass(frozen=True)
class LegTaskSpaceResult:
    left: OneLegTaskResult
    right: OneLegTaskResult
    target_x_m: float
    target_z_m: float
    mean_x_m: float
    mean_z_m: float
    mean_x_error_m: float
    mean_z_error_m: float
    posture: PostureTarget


class LegTaskSpaceController:
    def __init__(self, leg_config):
        self.c=leg_config
        b=leg_config.balance

        self.kin=TwoLinkLegKinematics(
            upper_length_m=b.upper_link_length_m,
            lower_length_m=b.lower_link_length_m,
            upper_nominal_angle_rad=b.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=b.knee_nominal_relative_angle_rad,
        )

        self.ff=LegLoadFeedforward(leg_config)
        self.posture=ConstrainedLegPosture(leg_config, self.kin)

        self.lh=JointTorqueController(
            leg_config.torque_control.hip
        )
        self.rh=JointTorqueController(
            leg_config.torque_control.hip
        )
        self.lk=JointTorqueController(
            leg_config.torque_control.knee
        )
        self.rk=JointTorqueController(
            leg_config.torque_control.knee
        )

    def reset(self):
        for controller in (
            self.lh,self.rh,self.lk,self.rk
        ):
            controller.reset()
        self.posture.reset()

    def _soft_stop(self, q, qd, lower, upper):
        c=self.c.task_space
        lower=float(lower); upper=float(upper)
        q=float(q); qd=float(qd)

        if q > upper:
            penetration=q-upper
            return float(
                -c.soft_stop_stiffness_nm_rad*penetration
                -c.soft_stop_damping_nm_per_rad_s*max(qd,0.0)
            )

        if q < lower:
            penetration=q-lower
            return float(
                -c.soft_stop_stiffness_nm_rad*penetration
                -c.soft_stop_damping_nm_per_rad_s*min(qd,0.0)
            )

        return 0.0

    def _one(
        self,
        *,
        leg,
        hip_torque_controller,
        knee_torque_controller,
        target_x_m,
        target_z_m,
        body_pitch_rad,
        longitudinal_accel_m_s2,
        contact_load_scale,
        vertical_damping_scale,
        x_stiffness_n_m,
        dt,
    ):
        c=self.c.task_space

        state=self.kin.state(
            hip_rad=leg.hip.position_rad,
            knee_rad=leg.knee.position_rad,
            hip_rate_rad_s=leg.hip.velocity_rad_s,
            knee_rate_rad_s=leg.knee.velocity_rad_s,
        )

        ex=float(target_x_m-state.x_m)
        ez=float(target_z_m-state.z_m)

        fx=float(np.clip(
            float(x_stiffness_n_m)*ex
            - c.x_damping_n_s_m*state.x_velocity_m_s,
            -c.x_force_limit_n,
            +c.x_force_limit_n,
        ))

        fz=float(np.clip(
            c.z_stiffness_n_m*ez
            - (c.z_damping_n_s_m*vertical_damping_scale)
              *state.z_velocity_m_s,
            -c.z_force_limit_n,
            +c.z_force_limit_n,
        ))

        task=state.jacobian.T@np.array([fx,fz],dtype=float)

        # Small direct joint-rate damping remains active even if Cartesian
        # Jacobian geometry becomes poorly conditioned.
        task-=(
            c.joint_viscous_damping_nm_per_rad_s
            * np.array([
                leg.hip.velocity_rad_s,
                leg.knee.velocity_rad_s,
            ],dtype=float)
        )

        soft=np.array([
            self._soft_stop(
                leg.hip.position_rad,
                leg.hip.velocity_rad_s,
                c.hip_soft_min_rad,
                c.hip_soft_max_rad,
            ),
            self._soft_stop(
                leg.knee.position_rad,
                leg.knee.velocity_rad_s,
                c.knee_soft_min_rad,
                c.knee_soft_max_rad,
            ),
        ],dtype=float)

        ff=self.ff.one_side(
            hip_rad=leg.hip.position_rad,
            knee_rad=leg.knee.position_rad,
            body_pitch_rad=body_pitch_rad,
            longitudinal_accel_m_s2=longitudinal_accel_m_s2,
            contact_scale=contact_load_scale,
        )

        requested=np.array([
            task[0]+ff.hip_nm+soft[0],
            task[1]+ff.knee_nm+soft[1],
        ],dtype=float)

        hip=hip_torque_controller.update(
            requested_nm=float(requested[0]),
            dt=dt,
        )
        knee=knee_torque_controller.update(
            requested_nm=float(requested[1]),
            dt=dt,
        )

        return OneLegTaskResult(
            hip_nm=hip.commanded_nm,
            knee_nm=knee.commanded_nm,
            hip_requested_nm=float(requested[0]),
            knee_requested_nm=float(requested[1]),
            hip_task_nm=float(task[0]),
            knee_task_nm=float(task[1]),
            hip_ff_nm=float(ff.hip_nm),
            knee_ff_nm=float(ff.knee_nm),
            hip_soft_stop_nm=float(soft[0]),
            knee_soft_stop_nm=float(soft[1]),
            hip_utilization=hip.utilization,
            knee_utilization=knee.utilization,
            torque_limited=bool(
                hip.normal_limit_active
                or hip.slew_limit_active
                or knee.normal_limit_active
                or knee.slew_limit_active
            ),
            x_m=state.x_m,
            z_m=state.z_m,
            x_velocity_m_s=state.x_velocity_m_s,
            z_velocity_m_s=state.z_velocity_m_s,
            x_error_m=ex,
            z_error_m=ez,
        )

    def update(
        self,
        *,
        support_shift_m,
        manual_hip_offset_rad,
        manual_knee_offset_rad,
        longitudinal_accel_m_s2,
        contact_load_scale,
        flight_retract_m,
        landing_vertical_damping_scale,
        dynamic_hip_max_rad=None,
        state: RobotState,
        dt,
    ):
        c = self.c.task_space
        posture = self.posture.update(
            requested_hip_rad=manual_hip_offset_rad,
            knee_bias_rad=manual_knee_offset_rad,
            support_shift_m=support_shift_m,
            dt=dt,
            dynamic_hip_max_rad=dynamic_hip_max_rad,
        )
        target_x = posture.target_x_m
        target_z = posture.target_z_m + float(flight_retract_m)
        fold_blend = float(np.clip(
            (posture.feasible_hip_rad-c.folded_stiffness_start_hip_rad)
            / max(c.hip_soft_max_rad-c.folded_stiffness_start_hip_rad, 1e-9),
            0.0, 1.0,
        ))
        x_stiffness = (
            (1.0-fold_blend)*c.x_stiffness_n_m
            + fold_blend*c.folded_x_stiffness_n_m
        )

        _,body_pitch,_=quaternion_wxyz_to_rpy(
            state.imu.orientation_wxyz
        )

        left=self._one(
            leg=state.left,
            hip_torque_controller=self.lh,
            knee_torque_controller=self.lk,
            target_x_m=target_x,
            target_z_m=target_z,
            body_pitch_rad=body_pitch,
            longitudinal_accel_m_s2=longitudinal_accel_m_s2,
            contact_load_scale=contact_load_scale,
            vertical_damping_scale=landing_vertical_damping_scale,
            x_stiffness_n_m=x_stiffness,
            dt=dt,
        )

        right=self._one(
            leg=state.right,
            hip_torque_controller=self.rh,
            knee_torque_controller=self.rk,
            target_x_m=target_x,
            target_z_m=target_z,
            body_pitch_rad=body_pitch,
            longitudinal_accel_m_s2=longitudinal_accel_m_s2,
            contact_load_scale=contact_load_scale,
            vertical_damping_scale=landing_vertical_damping_scale,
            x_stiffness_n_m=x_stiffness,
            dt=dt,
        )

        return LegTaskSpaceResult(
            left=left,
            right=right,
            target_x_m=target_x,
            target_z_m=target_z,
            mean_x_m=0.5*(left.x_m+right.x_m),
            mean_z_m=0.5*(left.z_m+right.z_m),
            mean_x_error_m=0.5*(left.x_error_m+right.x_error_m),
            mean_z_error_m=0.5*(left.z_error_m+right.z_error_m),
            posture=posture,
        )
