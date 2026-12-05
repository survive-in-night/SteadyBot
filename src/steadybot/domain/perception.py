"""Portable perception data that is independent of MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarScan:
    """One planar lidar scan in the named robot sensor frame.

    Angles are measured around body +Z from body +X.  A range equal to
    ``max_range_m`` with ``hit_mask=False`` means that no return was received.
    """

    time_s: float
    frame_id: str
    angles_rad: np.ndarray
    ranges_m: np.ndarray
    hit_mask: np.ndarray
    min_range_m: float
    max_range_m: float


@dataclass(frozen=True)
class DualLidarScan:
    left: LidarScan
    right: LidarScan
