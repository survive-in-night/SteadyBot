"""MuJoCo implementation of SteadyBot's two planar scanning lidars.

This module simulates a real exteroceptive sensor.  It never writes qpos,
qvel, controls, contacts, or forces, and its output is deliberately kept out
of the balance controller's runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from steadybot.domain.perception import DualLidarScan, LidarScan


@dataclass(frozen=True)
class PlanarLidarConfig:
    ray_count: int = 61
    min_range_m: float = 0.05
    max_range_m: float = 6.0

    def __post_init__(self) -> None:
        if self.ray_count < 2:
            raise ValueError("A scanning lidar needs at least two rays.")
        if not 0.0 < self.min_range_m < self.max_range_m:
            raise ValueError("Expected 0 < min_range_m < max_range_m.")


@dataclass(frozen=True)
class LidarRayGeometry:
    origins_world_m: np.ndarray
    endpoints_world_m: np.ndarray
    hit_mask: np.ndarray


@dataclass(frozen=True)
class DualLidarRayGeometry:
    left: LidarRayGeometry
    right: LidarRayGeometry


class MujocoDualLidar:
    """Cast two contiguous 90-degree fans from chassis-mounted sites."""

    LEFT_LIMITS_RAD = (0.0, math.pi / 2.0)
    RIGHT_LIMITS_RAD = (-math.pi / 2.0, 0.0)

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: PlanarLidarConfig | None = None,
    ) -> None:
        self._model = model
        self._data = data
        self.config = config or PlanarLidarConfig()
        self._base_body_id = model.body("base").id
        self._site_ids = {
            "left_lidar": model.site("left_lidar_site").id,
            "right_lidar": model.site("right_lidar_site").id,
        }
        self._angles = {
            "left_lidar": np.linspace(
                *self.LEFT_LIMITS_RAD,
                self.config.ray_count,
                dtype=float,
            ),
            "right_lidar": np.linspace(
                *self.RIGHT_LIMITS_RAD,
                self.config.ray_count,
                dtype=float,
            ),
        }
        self.latest_geometry: DualLidarRayGeometry | None = None

    def _scan_one(self, frame_id: str) -> tuple[LidarScan, LidarRayGeometry]:
        site_id = self._site_ids[frame_id]
        origin = np.asarray(self._data.site_xpos[site_id], dtype=float).copy()
        body_rotation = np.asarray(
            self._data.xmat[self._base_body_id], dtype=float
        ).reshape(3, 3)
        angles = self._angles[frame_id]

        ranges = np.full(angles.shape, self.config.max_range_m, dtype=float)
        hits = np.zeros(angles.shape, dtype=bool)
        origins = np.repeat(origin[None, :], angles.size, axis=0)
        endpoints = np.empty_like(origins)

        for index, angle in enumerate(angles):
            direction_body = np.array(
                [math.cos(float(angle)), math.sin(float(angle)), 0.0],
                dtype=float,
            )
            direction_world = body_rotation @ direction_body
            geom_id = np.array([-1], dtype=np.int32)
            distance = float(
                mujoco.mj_ray(
                    self._model,
                    self._data,
                    origin,
                    direction_world,
                    None,
                    True,
                    self._base_body_id,
                    geom_id,
                )
            )
            if self.config.min_range_m <= distance <= self.config.max_range_m:
                ranges[index] = distance
                hits[index] = True
            endpoints[index] = origin + ranges[index] * direction_world

        return (
            LidarScan(
                time_s=float(self._data.time),
                frame_id=frame_id,
                angles_rad=angles.copy(),
                ranges_m=ranges,
                hit_mask=hits,
                min_range_m=self.config.min_range_m,
                max_range_m=self.config.max_range_m,
            ),
            LidarRayGeometry(
                origins_world_m=origins,
                endpoints_world_m=endpoints,
                hit_mask=hits,
            ),
        )

    def scan(self) -> DualLidarScan:
        left, left_geometry = self._scan_one("left_lidar")
        right, right_geometry = self._scan_one("right_lidar")
        self.latest_geometry = DualLidarRayGeometry(
            left=left_geometry,
            right=right_geometry,
        )
        return DualLidarScan(left=left, right=right)
