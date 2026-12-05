"""IMU-predicted, contact-gated forward velocity observer for revision 28."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ForwardVelocityEstimate:
    raw_m_s: float
    filtered_m_s: float
    predicted_m_s: float
    innovation_m_s: float
    left_raw_m_s: float
    right_raw_m_s: float
    side_disagreement_m_s: float
    encoder_confidence: float
    imu_forward_accel_m_s2: float
    imu_forward_accel_filtered_m_s2: float


class ForwardVelocityEstimator:
    def __init__(self, *, wheel_radius_m, upper_link_length_m,
                 lower_link_length_m, upper_nominal_angle_rad,
                 knee_nominal_relative_angle_rad, config):
        self.r = float(wheel_radius_m)
        self.l1 = float(upper_link_length_m)
        self.l2 = float(lower_link_length_m)
        self.nom1 = float(upper_nominal_angle_rad)
        self.nomd = float(knee_nominal_relative_angle_rad)
        self.c = config
        self.reset()

    def reset(self):
        self._v = None
        self._a_imu = None

    @staticmethod
    def _confidence(value, full, zero):
        value = abs(float(value))
        full = max(0.0, float(full))
        zero = max(full + 1e-9, float(zero))
        if value <= full:
            return 1.0
        if value >= zero:
            return 0.0
        return float(1.0-(value-full)/(zero-full))

    @staticmethod
    def _rotation_matrix_wxyz(q):
        w, x, y, z = [float(v) for v in q]
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ], dtype=float)

    def _imu_forward_accel(self, state):
        R = self._rotation_matrix_wxyz(state.imu.orientation_wxyz)
        accel_local = np.asarray(state.imu.accel_m_s2, dtype=float)
        gravity_world = np.array([0.0, 0.0, -self.c.gravity_m_s2], dtype=float)
        gravity_local = R.T @ gravity_world
        actual_local = accel_local + gravity_local
        actual_world = R @ actual_local

        forward_world = R[:, 0].copy()
        forward_world[2] = 0.0
        n = float(np.linalg.norm(forward_world))
        if n < 1e-9:
            return 0.0
        forward_world /= n
        a = float(np.dot(actual_world, forward_world))
        return float(np.clip(
            a,
            -self.c.prediction_accel_limit_m_s2,
            +self.c.prediction_accel_limit_m_s2,
        ))

    def _one(self, leg, pitch_rate):
        qh = float(leg.hip.position_rad)
        qk = float(leg.knee.position_rad)
        qhd = float(leg.hip.velocity_rad_s)
        qkd = float(leg.knee.velocity_rad_s)
        qw = float(leg.wheel.velocity_rad_s)

        t1 = self.nom1 + qh
        t2 = t1 + self.nomd + qk
        jh = -self.l1*math.cos(t1) - self.l2*math.cos(t2)
        jk = -self.l2*math.cos(t2)
        relative_x_rate = jh*qhd + jk*qkd
        omega_abs = float(pitch_rate) + qhd + qkd + qw
        return float(self.r*omega_abs - relative_x_rate)

    def update_measurements(self, *, left_raw_m_s, right_raw_m_s,
                            imu_forward_accel_m_s2,
                            encoder_contact_blend, dt):
        c = self.c
        dt = max(0.0, float(dt))
        raw = 0.5*(float(left_raw_m_s)+float(right_raw_m_s))
        disagreement = abs(float(left_raw_m_s)-float(right_raw_m_s))
        imu_accel = float(np.clip(
            imu_forward_accel_m_s2,
            -c.prediction_accel_limit_m_s2,
            +c.prediction_accel_limit_m_s2,
        ))

        if self._a_imu is None:
            self._a_imu = imu_accel
        else:
            tau = max(c.imu_accel_filter_tau_s, 1e-6)
            alpha = dt/(tau+dt)
            self._a_imu += alpha*(imu_accel-self._a_imu)

        if self._v is None:
            self._v = float(np.clip(
                raw,
                -c.init_speed_limit_m_s,
                +c.init_speed_limit_m_s,
            ))

        predicted = float(self._v + self._a_imu*dt)
        innovation = float(raw-predicted)
        kinematic_conf = (
            self._confidence(innovation, c.innovation_full_m_s, c.innovation_zero_m_s)
            * self._confidence(
                disagreement,
                c.side_disagreement_full_m_s,
                c.side_disagreement_zero_m_s,
            )
        )
        contact = float(np.clip(encoder_contact_blend, 0.0, 1.0))
        confidence = contact * max(c.min_encoder_confidence, kinematic_conf)
        max_correction = c.max_encoder_correction_accel_m_s2*dt
        correction = float(np.clip(
            confidence*innovation,
            -max_correction,
            +max_correction,
        ))
        self._v = float(predicted+correction)

        return (
            raw, self._v, predicted, innovation, disagreement, confidence,
            imu_accel, float(self._a_imu),
        )

    def update(self, *, state, encoder_contact_blend, dt):
        pitch_rate = float(state.imu.gyro_rad_s[1])
        left = self._one(state.left, pitch_rate)
        right = self._one(state.right, pitch_rate)
        imu_accel = self._imu_forward_accel(state)

        (raw, estimated, predicted, innovation, disagreement, confidence,
         imu_raw, imu_filtered) = self.update_measurements(
            left_raw_m_s=left,
            right_raw_m_s=right,
            imu_forward_accel_m_s2=imu_accel,
            encoder_contact_blend=encoder_contact_blend,
            dt=dt,
        )

        return ForwardVelocityEstimate(
            raw_m_s=raw,
            filtered_m_s=estimated,
            predicted_m_s=predicted,
            innovation_m_s=innovation,
            left_raw_m_s=left,
            right_raw_m_s=right,
            side_disagreement_m_s=disagreement,
            encoder_confidence=confidence,
            imu_forward_accel_m_s2=imu_raw,
            imu_forward_accel_filtered_m_s2=imu_filtered,
        )
