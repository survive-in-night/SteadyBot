"""High-level path following; low-level motion handlers never see waypoints."""

from __future__ import annotations

from dataclasses import dataclass
import math

from steadybot.domain.motion import BehaviorRequest, MotionCommand


@dataclass(frozen=True)
class Pose2D:
    x_m: float
    y_m: float
    heading_rad: float


@dataclass(frozen=True)
class Waypoint:
    x_m: float
    y_m: float
    speed_m_s: float


@dataclass(frozen=True)
class TrajectoryFollowerConfig:
    waypoint_tolerance_m: float = 0.08
    heading_gain_s_inv: float = 2.0
    max_yaw_rate_rad_s: float = 1.0


class TrajectoryFollower:
    def __init__(self, config: TrajectoryFollowerConfig = TrajectoryFollowerConfig()):
        self.config = config
        self._index = 0

    def reset(self) -> None:
        self._index = 0

    @staticmethod
    def _wrap(value: float) -> float:
        return math.atan2(math.sin(value), math.cos(value))

    def update(self, pose: Pose2D, path: tuple[Waypoint, ...], *, sequence=0,
               timestamp_s=0.0) -> MotionCommand:
        if not path:
            return MotionCommand(behavior=BehaviorRequest.STAND, sequence=sequence,
                                 timestamp_s=timestamp_s)
        self._index = min(self._index, len(path) - 1)
        target = path[self._index]
        distance = math.hypot(target.x_m-pose.x_m, target.y_m-pose.y_m)
        if distance <= self.config.waypoint_tolerance_m and self._index < len(path)-1:
            self._index += 1
            target = path[self._index]
            distance = math.hypot(target.x_m-pose.x_m, target.y_m-pose.y_m)
        if distance <= self.config.waypoint_tolerance_m and self._index == len(path)-1:
            return MotionCommand(behavior=BehaviorRequest.STOP, sequence=sequence,
                                 timestamp_s=timestamp_s)
        desired = math.atan2(target.y_m-pose.y_m, target.x_m-pose.x_m)
        error = self._wrap(desired-pose.heading_rad)
        yaw_rate = max(-self.config.max_yaw_rate_rad_s,
                       min(self.config.max_yaw_rate_rad_s,
                           self.config.heading_gain_s_inv*error))
        return MotionCommand(
            behavior=BehaviorRequest.DRIVE,
            vx_m_s=max(0.0, target.speed_m_s)*max(0.0, math.cos(error)),
            yaw_rate_rad_s=yaw_rate,
            sequence=sequence,
            timestamp_s=timestamp_s,
        )
