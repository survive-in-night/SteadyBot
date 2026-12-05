"""Proprioceptive GROUND / AIRBORNE / LANDING estimator for revision 28."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import numpy as np

from steadybot.control.leg_kinematics import TwoLinkLegKinematics


class ContactPhase(str, Enum):
    GROUND = "GROUND"
    AIRBORNE = "AIRBORNE"
    LANDING = "LANDING"


@dataclass(frozen=True)
class ContactPhaseEstimate:
    phase: ContactPhase
    raw_confidence: float
    filtered_confidence: float
    ground_control_blend: float
    landing_blend: float
    imu_accel_norm_m_s2: float
    mean_leg_extension_m: float
    contact_load_scale: float


class SupportContactObserver:
    def __init__(self, *, config, upper_link_length_m, lower_link_length_m,
                 upper_nominal_angle_rad, knee_nominal_relative_angle_rad):
        self.c = config
        self.kin = TwoLinkLegKinematics(
            upper_length_m=upper_link_length_m,
            lower_length_m=lower_link_length_m,
            upper_nominal_angle_rad=upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=knee_nominal_relative_angle_rad,
        )
        self.reset()

    def reset(self):
        self.phase = ContactPhase.GROUND
        self.confidence = 1.0
        self._transition_time = 0.0
        self._landing_elapsed = 0.0

    @staticmethod
    def _rise(value, zero, full):
        full = max(float(zero) + 1e-9, float(full))
        value = float(value)
        if value <= zero:
            return 0.0
        if value >= full:
            return 1.0
        return float((value-zero)/(full-zero))

    @staticmethod
    def _fall(value, full, zero):
        zero = max(float(full) + 1e-9, float(zero))
        value = float(value)
        if value <= full:
            return 1.0
        if value >= zero:
            return 0.0
        return float(1.0-(value-full)/(zero-full))

    def _mean_extension(self, state):
        ext = []
        for leg in (state.left, state.right):
            _, z = self.kin.forward(leg.hip.position_rad, leg.knee.position_rad)
            ext.append(max(0.0, self.kin.neutral_z_m - float(z)))
        return float(0.5*(ext[0]+ext[1]))

    def update(self, *, state, dt):
        c = self.c
        dt = max(0.0, float(dt))
        accel_norm = float(np.linalg.norm(np.asarray(state.imu.accel_m_s2, dtype=float)))
        extension = self._mean_extension(state)

        accel_conf = self._rise(
            accel_norm,
            c.accel_norm_airborne_m_s2,
            c.accel_norm_ground_m_s2,
        )
        extension_conf = self._fall(
            extension,
            c.extension_ground_m,
            c.extension_airborne_m,
        )
        raw = float(min(accel_conf, extension_conf))

        tau = c.confidence_fall_tau_s if raw < self.confidence else c.confidence_rise_tau_s
        alpha = 1.0 if tau <= 1e-9 else dt/(tau+dt)
        self.confidence = float(np.clip(
            self.confidence + alpha*(raw-self.confidence), 0.0, 1.0
        ))

        if self.phase is ContactPhase.GROUND:
            if self.confidence < c.airborne_enter_confidence:
                self._transition_time += dt
                if self._transition_time >= c.transition_dwell_s:
                    self.phase = ContactPhase.AIRBORNE
                    self._transition_time = 0.0
                    self._landing_elapsed = 0.0
            else:
                self._transition_time = 0.0

        elif self.phase is ContactPhase.AIRBORNE:
            if self.confidence > c.landing_enter_confidence:
                self._transition_time += dt
                if self._transition_time >= c.transition_dwell_s:
                    self.phase = ContactPhase.LANDING
                    self._transition_time = 0.0
                    self._landing_elapsed = 0.0
            else:
                self._transition_time = 0.0

        else:  # LANDING
            if self.confidence < c.airborne_enter_confidence:
                self.phase = ContactPhase.AIRBORNE
                self._transition_time = 0.0
                self._landing_elapsed = 0.0
            else:
                self._landing_elapsed += dt
                if (self.confidence > c.landing_enter_confidence
                        and self._landing_elapsed >= c.landing_settle_s):
                    self.phase = ContactPhase.GROUND
                    self._transition_time = 0.0
                    self._landing_elapsed = 0.0

        if self.phase is ContactPhase.GROUND:
            ground_blend, landing_blend = 1.0, 0.0
        elif self.phase is ContactPhase.AIRBORNE:
            ground_blend, landing_blend = 0.0, 0.0
        else:
            progress = float(np.clip(
                self._landing_elapsed/max(c.landing_settle_s, 1e-9), 0.0, 1.0
            ))
            ground_blend, landing_blend = progress, 1.0-progress

        ground_blend = float(min(ground_blend, self.confidence))

        return ContactPhaseEstimate(
            phase=self.phase,
            raw_confidence=raw,
            filtered_confidence=float(self.confidence),
            ground_control_blend=ground_blend,
            landing_blend=float(landing_blend),
            imu_accel_norm_m_s2=accel_norm,
            mean_leg_extension_m=extension,
            contact_load_scale=ground_blend,
        )
