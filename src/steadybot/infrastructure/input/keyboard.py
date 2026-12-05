"""Stateful command source for interactive keyboard control.

Important architectural point
-----------------------------
This class DOES NOT know GLFW key codes and does not know MuJoCo.

It receives semantic `RobotInputAction` values such as:

    DRIVE_FASTER
    TURN_LEFT
    RESET_SIMULATION

The MuJoCo/GLFW-specific conversion from an integer key code to one of these
actions lives in:

    infrastructure/mujoco/key_adapter.py

That keeps UI-library details out of the command-state logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import Lock

import numpy as np

from steadybot.domain.model import UserCommand
from steadybot.domain.motion import BehaviorRequest, MotionCommand
from steadybot.infrastructure.input.actions import RobotInputAction


@dataclass(frozen=True)
class KeyboardConfig:
    """How much one key event changes the current command."""

    speed_step_m_s: float = 0.10
    yaw_step_rad_s: float = 0.10

    joint_step_rad: float = math.radians(3.0)

    max_speed_m_s: float = 1.0
    max_yaw_rad_s: float = 0.80

    min_hip_rad: float = math.radians(-16.0)
    max_hip_rad: float = math.radians(+28.0)

    min_knee_rad: float = math.radians(-58.0)
    max_knee_rad: float = math.radians(+22.0)


class KeyboardCommandSource:
    """Stores the currently requested high-level motion.

    Arrow-key behavior is setpoint based:

        Up    -> increase requested forward speed
        Down  -> decrease requested forward speed
        Left  -> increase requested left yaw rate
        Right -> increase requested right yaw rate

    Space immediately returns both drive commands to zero.

    Why use a Lock?
    ---------------
    The viewer keyboard callback can run from a different thread than the
    physics/control loop. Without a lock, one thread could read the command
    while the other thread is halfway through modifying it.
    """

    def __init__(self, config: KeyboardConfig | None = None) -> None:
        self._cfg = config or KeyboardConfig()

        self._speed = 0.0
        self._yaw = 0.0
        self._hip = 0.0
        self._knee = 0.0

        self._reset = False
        self._lock = Lock()

    def on_action(self, action: RobotInputAction) -> None:
        """Apply one semantic input action."""

        with self._lock:
            # ---------------------- driving -------------------------------
            if action is RobotInputAction.DRIVE_FASTER:
                self._speed += self._cfg.speed_step_m_s

            elif action is RobotInputAction.DRIVE_SLOWER:
                self._speed -= self._cfg.speed_step_m_s

            elif action is RobotInputAction.TURN_LEFT:
                self._yaw += self._cfg.yaw_step_rad_s

            elif action is RobotInputAction.TURN_RIGHT:
                self._yaw -= self._cfg.yaw_step_rad_s

            elif action is RobotInputAction.STOP_DRIVE:
                self._speed = 0.0
                self._yaw = 0.0

            # ---------------------- leg service controls ------------------
            elif action is RobotInputAction.HIP_TARGET_UP:
                self._hip += self._cfg.joint_step_rad

            elif action is RobotInputAction.HIP_TARGET_DOWN:
                self._hip -= self._cfg.joint_step_rad

            elif action is RobotInputAction.KNEE_TARGET_UP:
                self._knee += self._cfg.joint_step_rad

            elif action is RobotInputAction.KNEE_TARGET_DOWN:
                self._knee -= self._cfg.joint_step_rad

            elif action is RobotInputAction.NEUTRAL_LEGS:
                self._hip = 0.0
                self._knee = 0.0

            # ---------------------- simulation ----------------------------
            elif action is RobotInputAction.RESET_SIMULATION:
                self._speed = 0.0
                self._yaw = 0.0
                self._hip = 0.0
                self._knee = 0.0
                self._reset = True

            # Safety limits. np.clip(value, min, max) clamps a number.
            self._speed = float(
                np.clip(
                    self._speed,
                    -self._cfg.max_speed_m_s,
                    self._cfg.max_speed_m_s,
                )
            )
            self._yaw = float(
                np.clip(
                    self._yaw,
                    -self._cfg.max_yaw_rad_s,
                    self._cfg.max_yaw_rad_s,
                )
            )
            self._hip = float(
                np.clip(
                    self._hip,
                    self._cfg.min_hip_rad,
                    self._cfg.max_hip_rad,
                )
            )
            self._knee = float(
                np.clip(
                    self._knee,
                    self._cfg.min_knee_rad,
                    self._cfg.max_knee_rad,
                )
            )

    def current_command(self) -> UserCommand:
        """Return an immutable snapshot of the current request."""

        with self._lock:
            return UserCommand(
                forward_speed_m_s=self._speed,
                yaw_rate_rad_s=self._yaw,
                hip_target_rad=self._hip,
                knee_target_rad=self._knee,
            )

    def current_motion_command(self) -> MotionCommand:
        """New high-level command; service joint offsets remain PID-only."""
        with self._lock:
            moving = abs(self._speed) > 1e-9 or abs(self._yaw) > 1e-9
            return MotionCommand(
                behavior=BehaviorRequest.AUTO if moving else BehaviorRequest.STOP,
                vx_m_s=self._speed,
                yaw_rate_rad_s=self._yaw,
            )

    def consume_reset_request(self) -> bool:
        """Return reset=True exactly once per RESET_SIMULATION action."""

        with self._lock:
            result = self._reset
            self._reset = False
            return result
