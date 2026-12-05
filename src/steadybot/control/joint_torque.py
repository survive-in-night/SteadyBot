"""Real-robot-oriented joint torque envelope.

MuJoCo `motor` actuators already accept torque commands directly.  Adding a
second fake PID around that ideal torque would make the simulation *less*
representative of a real robot.

Instead v26 models the layer that really exists between high-level impedance
control and a motor driver:

    desired joint torque
        |
        v
    NORMAL torque clamp
        |
        v
    torque slew/rate limit
        |
        v
    HARD physical max clamp
        |
        v
    actuator command

On hardware the last step maps to the motor driver's current/torque loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from steadybot.control.config import (
    JointTorqueControlConfig,
)


@dataclass(frozen=True)
class JointTorqueResult:
    requested_nm: float
    normal_limited_nm: float
    commanded_nm: float

    normal_limit_nm: float
    max_possible_nm: float

    normal_limit_active: bool
    slew_limit_active: bool

    @property
    def utilization(self) -> float:
        return float(
            abs(self.commanded_nm)
            / max(
                self.max_possible_nm,
                1e-9,
            )
        )


class JointTorqueController:
    def __init__(
        self,
        config: JointTorqueControlConfig,
    ) -> None:
        self._config = config
        self._last_command_nm = 0.0

    def reset(self) -> None:
        self._last_command_nm = 0.0

    def update(
        self,
        *,
        requested_nm: float,
        dt: float,
    ) -> JointTorqueResult:
        c = self._config

        hard_max = max(
            0.0,
            float(c.max_possible_nm),
        )

        normal_max = float(
            np.clip(
                c.normal_limit_nm,
                0.0,
                hard_max,
            )
        )

        requested = float(
            np.clip(
                requested_nm,
                -hard_max,
                +hard_max,
            )
        )

        normal_limited = float(
            np.clip(
                requested,
                -normal_max,
                +normal_max,
            )
        )

        normal_active = (
            abs(
                normal_limited
                - requested
            )
            > 1e-12
        )

        max_step = (
            max(
                0.0,
                float(c.slew_rate_nm_s),
            )
            * max(
                0.0,
                float(dt),
            )
        )

        if max_step <= 0.0:
            commanded = normal_limited
            slew_active = False
        else:
            delta = (
                normal_limited
                - self._last_command_nm
            )

            limited_delta = float(
                np.clip(
                    delta,
                    -max_step,
                    +max_step,
                )
            )

            commanded = (
                self._last_command_nm
                + limited_delta
            )

            slew_active = (
                abs(
                    limited_delta
                    - delta
                )
                > 1e-12
            )

        commanded = float(
            np.clip(
                commanded,
                -hard_max,
                +hard_max,
            )
        )

        self._last_command_nm = (
            commanded
        )

        return JointTorqueResult(
            requested_nm=float(
                requested_nm
            ),
            normal_limited_nm=(
                normal_limited
            ),
            commanded_nm=(
                commanded
            ),

            normal_limit_nm=(
                normal_max
            ),
            max_possible_nm=(
                hard_max
            ),

            normal_limit_active=(
                normal_active
            ),
            slew_limit_active=(
                slew_active
            ),
        )
