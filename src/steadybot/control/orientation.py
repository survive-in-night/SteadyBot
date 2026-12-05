"""Orientation helpers.

MuJoCo gives body orientation as quaternion [w, x, y, z]. The controller uses
pitch for balancing and yaw for heading hold.
"""
import math
import numpy as np


def quaternion_wxyz_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = [float(v) for v in q]

    roll = math.atan2(
        2.0 * (w*x + y*z),
        1.0 - 2.0 * (x*x + y*y),
    )

    sinp = 2.0 * (w*y - z*x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    yaw = math.atan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z),
    )
    return roll, pitch, yaw


def wrap_angle_rad(angle: float) -> float:
    """Map any angle to [-pi, +pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
