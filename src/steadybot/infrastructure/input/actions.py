"""Semantic UI actions.

Why this exists
---------------
The command source should know WHAT the user wants:

    DRIVE_FASTER
    TURN_LEFT
    STOP

It should not know HOW a particular GUI library encodes an arrow key.

MuJoCo's viewer is currently backed by GLFW key codes, but that is an
infrastructure detail. Later we can add a gamepad, web UI, joystick, etc.,
without putting GLFW constants inside the command/state logic.
"""

from __future__ import annotations

from enum import Enum, auto


class RobotInputAction(Enum):
    """Actions understood by the interactive command source."""

    # Driving.
    DRIVE_FASTER = auto()
    DRIVE_SLOWER = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    STOP_DRIVE = auto()

    # Leg pose service controls.
    HIP_TARGET_UP = auto()
    HIP_TARGET_DOWN = auto()
    KNEE_TARGET_UP = auto()
    KNEE_TARGET_DOWN = auto()
    NEUTRAL_LEGS = auto()

    # Simulation service action.
    RESET_SIMULATION = auto()
