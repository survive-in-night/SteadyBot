"""Ground-contact-aware support target generator for revision 30."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from steadybot.control.config import LegBalanceConfig
from steadybot.control.leg_kinematics import TwoLinkLegKinematics
from steadybot.control.orientation import quaternion_wxyz_to_rpy
from steadybot.control.pid import PIDController
from steadybot.domain.model import RobotState


@dataclass(frozen=True)
class LegBalanceTarget:
    attitude_axle_shift_m: float
    total_axle_shift_m: float
    measured_axle_shift_m: float
    axle_shift_tracking_error_m: float
    neutral_axle_x_m: float
    neutral_axle_z_m: float
    target_axle_x_m: float
    target_axle_z_m: float


class LegBalanceController:
    def __init__(self, config: LegBalanceConfig):
        self.c=config
        self.pitch=PIDController(config.pitch_to_axle_pid)
        self.kin=TwoLinkLegKinematics(
            upper_length_m=config.upper_link_length_m,
            lower_length_m=config.lower_link_length_m,
            upper_nominal_angle_rad=config.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=config.knee_nominal_relative_angle_rad,
        )
        self._shift=0.0
        self._pitch_trim=0.0

    def reset(self):
        self.pitch.reset()
        self._shift=0.0
        self._pitch_trim=0.0

    def measure_axle_shift_m(self, state):
        hip=0.5*(state.left.hip.position_rad+state.right.hip.position_rad)
        knee=0.5*(state.left.knee.position_rad+state.right.knee.position_rad)
        x,_=self.kin.forward(hip,knee)
        return float(x-self.kin.neutral_x_m)

    def update(self, *, support_feedforward_axle_shift_m, ground_control_blend, state: RobotState, dt):
        _,pitch,_=quaternion_wxyz_to_rpy(state.imu.orientation_wxyz)
        rate=float(state.imu.gyro_rad_s[1])

        raw=-self.pitch.update(
            target=0.0,
            measurement=pitch,
            measurement_rate=rate,
            dt=dt,
            gain_scale=1.0,
        )
        ground_control_blend=float(np.clip(ground_control_blend,0.0,1.0))
        attitude=self.c.pitch_actuation_sign*raw*ground_control_blend

        # Slow IMU-only trim removes a posture/slope steady error by moving
        # the compliant support point.  Upright pitch reference stays zero.
        leak_tau = max(self.c.pitch_support_integral_leak_tau_s, 1e-6)
        self._pitch_trim *= float(np.exp(-max(float(dt), 0.0)/leak_tau))
        if ground_control_blend > 0.75 and abs(rate) < 0.25:
            self._pitch_trim += (
                self.c.pitch_actuation_sign
                * self.c.pitch_support_integral_gain_m_per_rad_s
                * float(pitch) * max(float(dt), 0.0)
            )
        self._pitch_trim = float(np.clip(
            self._pitch_trim,
            -self.c.pitch_support_integral_limit_m,
            +self.c.pitch_support_integral_limit_m,
        ))

        requested=float(np.clip(
            support_feedforward_axle_shift_m*ground_control_blend
            + attitude + self._pitch_trim*ground_control_blend,
            -self.c.total_axle_shift_limit_m,
            +self.c.total_axle_shift_limit_m,
        ))

        max_step=max(0.0,self.c.support_target_slew_m_s)*dt
        self._shift=float(
            self._shift
            + np.clip(
                requested-self._shift,
                -max_step,
                +max_step,
            )
        )

        measured=self.measure_axle_shift_m(state)

        return LegBalanceTarget(
            attitude_axle_shift_m=float(attitude),
            total_axle_shift_m=float(self._shift),
            measured_axle_shift_m=float(measured),
            axle_shift_tracking_error_m=float(self._shift-measured),
            neutral_axle_x_m=float(self.kin.neutral_x_m),
            neutral_axle_z_m=float(self.kin.neutral_z_m),
            target_axle_x_m=float(self.kin.neutral_x_m+self._shift),
            target_axle_z_m=float(self.kin.neutral_z_m),
        )
