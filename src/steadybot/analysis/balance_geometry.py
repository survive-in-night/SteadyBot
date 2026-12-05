"""Static center-of-mass analysis for the nominal MJCF pose.

This module answers a very specific question:

    "Where is the COMPLETE robot center of mass relative to the wheel axle?"

For a two-wheel inverted pendulum, two different conditions must not be
confused:

1. In the desired static equilibrium, the HORIZONTAL PROJECTION of the total
   center of mass should be close to the wheel-axle/contact line.

2. The center of mass itself must remain ABOVE the wheel axle. If the COM were
   literally at the axle center, the pendulum arm length would be ~0 and the
   model would no longer represent the intended wheeled inverted pendulum.

The analyzer walks the MJCF body tree, applies body `pos` and Euler rotations,
and mass-averages all explicit `<inertial>` elements.

The current robot uses rotations only around Y for the wheel-leg chain, but the
matrix code below supports general XYZ Euler values well enough for this model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class BalanceGeometryReport:
    total_mass_kg: float
    com_world_m: np.ndarray
    axle_midpoint_world_m: np.ndarray

    @property
    def forward_offset_m(self) -> float:
        """COM X minus axle X. Positive means COM is forward of axle."""
        return float(self.com_world_m[0] - self.axle_midpoint_world_m[0])

    @property
    def height_above_axle_m(self) -> float:
        """COM Z minus axle Z."""
        return float(self.com_world_m[2] - self.axle_midpoint_world_m[2])

    @property
    def distance_from_axle_m(self) -> float:
        """Planar X/Z distance between axle and total COM."""
        dx = self.forward_offset_m
        dz = self.height_above_axle_m
        return math.hypot(dx, dz)

    @property
    def static_trim_pitch_rad(self) -> float:
        """Pitch that would rotate the COM vector exactly above the axle.

        For a fixed robot posture and an axle used as the planar pivot:

            theta_trim = -atan2(dx, dz)

        If dx is already ~0, the required trim is ~0 degrees.
        """
        return -math.atan2(
            self.forward_offset_m,
            self.height_above_axle_m,
        )

    @property
    def is_inverted_pendulum_geometry(self) -> bool:
        return self.height_above_axle_m > 0.0


def _vector(text: str | None, *, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=float)
    return np.asarray([float(v) for v in text.split()], dtype=float)


def _rotation_xyz_degrees(euler_text: str | None) -> np.ndarray:
    """Create a rotation matrix from MJCF Euler values used by this model.

    The wheel-leg MJCF only uses a single Y rotation on articulated links, so
    the exact multi-axis convention is not ambiguous for the important chain.
    """
    rx, ry, rz = np.radians(_vector(euler_text, default=(0.0, 0.0, 0.0)))

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)

    return Rz @ Ry @ Rx


@dataclass
class _BodyPose:
    position: np.ndarray
    rotation: np.ndarray


class StaticBalanceGeometryAnalyzer:
    """Analyze nominal qpos=0 geometry from an MJCF XML file."""

    def __init__(self, model_xml: str | Path) -> None:
        self._model_xml = Path(model_xml)

    def analyze(self) -> BalanceGeometryReport:
        root = ET.parse(self._model_xml).getroot()
        worldbody = root.find('worldbody')
        if worldbody is None:
            raise ValueError('MJCF has no <worldbody>')

        mass_position_pairs: list[tuple[float, np.ndarray]] = []
        body_origins: dict[str, np.ndarray] = {}

        identity = _BodyPose(
            position=np.zeros(3, dtype=float),
            rotation=np.eye(3, dtype=float),
        )

        def visit(body: ET.Element, parent: _BodyPose) -> None:
            local_pos = _vector(body.get('pos'), default=(0.0, 0.0, 0.0))
            local_rot = _rotation_xyz_degrees(body.get('euler'))

            world_pos = parent.position + parent.rotation @ local_pos
            world_rot = parent.rotation @ local_rot
            pose = _BodyPose(world_pos, world_rot)

            name = body.get('name')
            if name:
                body_origins[name] = world_pos.copy()

            inertial = body.find('inertial')
            if inertial is not None:
                mass = float(inertial.get('mass'))
                inertial_local = _vector(
                    inertial.get('pos'),
                    default=(0.0, 0.0, 0.0),
                )
                inertial_world = world_pos + world_rot @ inertial_local
                mass_position_pairs.append((mass, inertial_world))

            for child in body.findall('body'):
                visit(child, pose)

        for top_body in worldbody.findall('body'):
            visit(top_body, identity)

        total_mass = sum(m for m, _ in mass_position_pairs)
        if total_mass <= 0.0:
            raise ValueError('No positive explicit inertial masses found')

        com = sum(
            (m * p for m, p in mass_position_pairs),
            start=np.zeros(3, dtype=float),
        ) / total_mass

        left_axle = body_origins['left_wheel']
        right_axle = body_origins['right_wheel']
        axle_midpoint = 0.5 * (left_axle + right_axle)

        return BalanceGeometryReport(
            total_mass_kg=float(total_mass),
            com_world_m=com,
            axle_midpoint_world_m=axle_midpoint,
        )


def format_balance_geometry_report(report: BalanceGeometryReport) -> str:
    """Human-readable startup report."""
    status = (
        'OK: COM is above the axle -> inverted-pendulum geometry'
        if report.is_inverted_pendulum_geometry
        else 'ERROR: COM is not above the axle'
    )

    return (
        '--- static balance geometry ---\n'
        f'total mass:          {report.total_mass_kg:.3f} kg\n'
        f'COM world X/Z:       {report.com_world_m[0]:+.5f} / '
        f'{report.com_world_m[2]:+.5f} m\n'
        f'axle midpoint X/Z:   {report.axle_midpoint_world_m[0]:+.5f} / '
        f'{report.axle_midpoint_world_m[2]:+.5f} m\n'
        f'COM forward offset:  {report.forward_offset_m * 1000:+.2f} mm\n'
        f'COM above axle:      {report.height_above_axle_m * 1000:.2f} mm\n'
        f'COM-axle distance:   {report.distance_from_axle_m * 1000:.2f} mm\n'
        f'static pitch trim:   {math.degrees(report.static_trim_pitch_rad):+.3f} deg\n'
        f'{status}\n'
        '-------------------------------'
    )
