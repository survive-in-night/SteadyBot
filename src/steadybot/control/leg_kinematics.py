"""Planar two-link wheel-leg kinematics used by v27+ task-space control."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class LegCartesianState:
    x_m: float
    z_m: float
    x_velocity_m_s: float
    z_velocity_m_s: float
    jacobian: np.ndarray


class TwoLinkLegKinematics:
    def __init__(
        self,
        *,
        upper_length_m: float,
        lower_length_m: float,
        upper_nominal_angle_rad: float,
        knee_nominal_relative_angle_rad: float,
    ):
        self.l1=float(upper_length_m)
        self.l2=float(lower_length_m)
        self.nom1=float(upper_nominal_angle_rad)
        self.nomd=float(knee_nominal_relative_angle_rad)
        x,z=self.forward(0.0,0.0)
        self.neutral_x_m=float(x)
        self.neutral_z_m=float(z)

    def _angles(self, hip_rad, knee_rad):
        t1=self.nom1+float(hip_rad)
        t2=t1+self.nomd+float(knee_rad)
        return t1,t2

    def forward(self, hip_rad, knee_rad):
        t1,t2=self._angles(hip_rad,knee_rad)
        x=-self.l1*math.sin(t1)-self.l2*math.sin(t2)
        z=-self.l1*math.cos(t1)-self.l2*math.cos(t2)
        return float(x),float(z)

    def jacobian(self, hip_rad, knee_rad):
        t1,t2=self._angles(hip_rad,knee_rad)
        return np.array([
            [
                -self.l1*math.cos(t1)-self.l2*math.cos(t2),
                -self.l2*math.cos(t2),
            ],
            [
                self.l1*math.sin(t1)+self.l2*math.sin(t2),
                self.l2*math.sin(t2),
            ],
        ], dtype=float)

    def state(self, *, hip_rad, knee_rad, hip_rate_rad_s, knee_rate_rad_s):
        J=self.jacobian(hip_rad,knee_rad)
        vel=J@np.array([hip_rate_rad_s,knee_rate_rad_s],dtype=float)
        x,z=self.forward(hip_rad,knee_rad)
        return LegCartesianState(
            x_m=x,
            z_m=z,
            x_velocity_m_s=float(vel[0]),
            z_velocity_m_s=float(vel[1]),
            jacobian=J,
        )

    def knee_solutions_for_x(self, *, hip_rad: float, target_x_m: float):
        """Return both analytical knee branches for a fixed HIP and support X."""
        t1 = self.nom1 + float(hip_rad)
        sine = (-float(target_x_m) - self.l1*math.sin(t1))/self.l2
        if sine < -1.0-1e-10 or sine > 1.0+1e-10:
            return ()
        sine = float(np.clip(sine, -1.0, 1.0))
        a = math.asin(sine)
        angles = (a, math.pi-a)
        return tuple(
            math.atan2(
                math.sin(t2-t1-self.nomd),
                math.cos(t2-t1-self.nomd),
            )
            for t2 in angles
        )

    def link_com_positions_from_axle(self, hip_rad: float, knee_rad: float):
        """Upper/lower link COM positions in chassis X/Z, relative to axle."""
        t1, t2 = self._angles(hip_rad, knee_rad)
        axle_x, axle_z = self.forward(hip_rad, knee_rad)
        upper = np.array([
            -0.5*self.l1*math.sin(t1)-axle_x,
            -0.5*self.l1*math.cos(t1)-axle_z,
        ])
        lower = np.array([
            -self.l1*math.sin(t1)-0.5*self.l2*math.sin(t2)-axle_x,
            -self.l1*math.cos(t1)-0.5*self.l2*math.cos(t2)-axle_z,
        ])
        return upper, lower
