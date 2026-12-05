"""Translate MuJoCo viewer key codes into semantic robot actions.

MuJoCo's passive Python viewer calls:

    key_callback(keycode)

for keyboard events.

The viewer uses GLFW-style key codes. We isolate those integer values in this
one infrastructure adapter instead of spreading numbers such as `265` through
the program.

GLFW arrow key values:
    RIGHT = 262
    LEFT  = 263
    DOWN  = 264
    UP    = 265

Printable ASCII keys keep their normal code values, e.g.:
    Space = 32
    R     = 82
    U     = 85

See GLFW's key-token definitions for those constants.
"""

from __future__ import annotations

from enum import IntEnum

from steadybot.infrastructure.input.actions import RobotInputAction
from steadybot.infrastructure.input.keyboard import KeyboardCommandSource


class GlfwKey(IntEnum):
    """Only the GLFW key constants used by this project."""

    SPACE = 32

    RIGHT = 262
    LEFT = 263
    DOWN = 264
    UP = 265

    # ASCII-compatible printable keys used for service controls.
    C = ord("C")
    I = ord("I")
    J = ord("J")
    K = ord("K")
    L = ord("L")
    R = ord("R")
    U = ord("U")


class MujocoKeyboardAdapter:
    """Adapter from viewer integer key codes to RobotInputAction.

    The mapping itself is declarative, which makes it easy to inspect and
    modify without touching PID/controller logic.
    """

    KEY_TO_ACTION: dict[int, RobotInputAction] = {
        int(GlfwKey.UP): RobotInputAction.DRIVE_FASTER,
        int(GlfwKey.DOWN): RobotInputAction.DRIVE_SLOWER,
        int(GlfwKey.LEFT): RobotInputAction.TURN_LEFT,
        int(GlfwKey.RIGHT): RobotInputAction.TURN_RIGHT,
        int(GlfwKey.SPACE): RobotInputAction.STOP_DRIVE,

        int(GlfwKey.U): RobotInputAction.HIP_TARGET_UP,
        int(GlfwKey.J): RobotInputAction.HIP_TARGET_DOWN,
        int(GlfwKey.I): RobotInputAction.KNEE_TARGET_UP,
        int(GlfwKey.K): RobotInputAction.KNEE_TARGET_DOWN,
        int(GlfwKey.C): RobotInputAction.NEUTRAL_LEGS,
        int(GlfwKey.R): RobotInputAction.RESET_SIMULATION,
    }

    def __init__(self, command_source: KeyboardCommandSource) -> None:
        self._command_source = command_source

    def on_keycode(self, keycode: int) -> None:
        """MuJoCo viewer callback.

        Unknown keys are intentionally ignored. This means opening the viewer
        and pressing one of its unrelated hotkeys cannot accidentally become a
        robot motion command.
        """

        action = self.KEY_TO_ACTION.get(int(keycode))

        if action is not None:
            self._command_source.on_action(action)
