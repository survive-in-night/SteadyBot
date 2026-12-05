"""Deterministic skill selection with explicit transition ownership."""

from __future__ import annotations

from dataclasses import dataclass
import math

from steadybot.domain.motion import BehaviorRequest, MotionSkill


@dataclass(frozen=True)
class SchedulerConfig:
    drive_enter_command: float = 0.04
    stand_enter_speed_m_s: float = 0.025
    stand_dwell_s: float = 0.30
    fallen_angle_rad: float = math.radians(55.0)
    fallen_dwell_s: float = 0.10
    get_up_exit_angle_rad: float = math.radians(15.0)
    get_up_exit_dwell_s: float = 0.50
    jump_min_duration_s: float = 0.60
    jump_max_duration_s: float = 3.0


class BehaviorManager:
    def __init__(self, config: SchedulerConfig = SchedulerConfig()) -> None:
        self.c = config
        self.reset()

    def reset(self) -> None:
        self.skill = MotionSkill.STAND
        self._fall_dwell = self._stand_dwell = self._upright_dwell = 0.0
        self._jump_time = 0.0
        self._jump_request_active = False
        self._getup_request_active = False

    def update(self, *, request: BehaviorRequest, vx: float, vy: float,
               yaw_rate: float, speed: float, roll: float, pitch: float,
               dt: float) -> MotionSkill:
        dt = max(0.0, float(dt))
        tilt = max(abs(float(roll)), abs(float(pitch)))
        self._fall_dwell = self._fall_dwell+dt if tilt >= self.c.fallen_angle_rad else 0.0
        getup_edge = request is BehaviorRequest.GET_UP and not self._getup_request_active
        self._getup_request_active = request is BehaviorRequest.GET_UP
        if getup_edge or self._fall_dwell >= self.c.fallen_dwell_s:
            self.skill = MotionSkill.GET_UP

        if self.skill is MotionSkill.GET_UP:
            self._upright_dwell = self._upright_dwell+dt if tilt <= self.c.get_up_exit_angle_rad else 0.0
            if self._upright_dwell < self.c.get_up_exit_dwell_s:
                return self.skill
            self.skill = MotionSkill.STAND
            self._upright_dwell = self._fall_dwell = 0.0

        jump_edge = request is BehaviorRequest.JUMP and not self._jump_request_active
        self._jump_request_active = request is BehaviorRequest.JUMP
        if jump_edge and self.skill is not MotionSkill.JUMP_LAND:
            self.skill = MotionSkill.JUMP_LAND
            self._jump_time = 0.0
        if self.skill is MotionSkill.JUMP_LAND:
            self._jump_time += dt
            stable = tilt <= self.c.get_up_exit_angle_rad and abs(speed) < 0.25
            if self._jump_time < self.c.jump_min_duration_s or (
                not stable and self._jump_time < self.c.jump_max_duration_s
            ):
                return self.skill
            self.skill = MotionSkill.DRIVE if abs(vx) >= self.c.drive_enter_command else MotionSkill.STAND

        magnitude = max(abs(vx), abs(vy), abs(yaw_rate))
        wants_drive = request is BehaviorRequest.DRIVE or (
            request is BehaviorRequest.AUTO and magnitude >= self.c.drive_enter_command
        )
        wants_stop = request in (BehaviorRequest.STOP, BehaviorRequest.STAND) or magnitude < self.c.drive_enter_command
        if wants_drive:
            self.skill = MotionSkill.DRIVE
            self._stand_dwell = 0.0
        elif self.skill is MotionSkill.DRIVE and wants_stop:
            self._stand_dwell = self._stand_dwell+dt if abs(speed) <= self.c.stand_enter_speed_m_s else 0.0
            if self._stand_dwell >= self.c.stand_dwell_s:
                self.skill = MotionSkill.STAND
        else:
            self.skill = MotionSkill.STAND
        return self.skill
