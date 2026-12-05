"""Compact telemetry shared by all motion handlers."""

from __future__ import annotations

import math


class MotionConsoleTelemetrySink:
    def __init__(self, minimum_period_s: float = 0.15) -> None:
        self.period = minimum_period_s
        self.last = float("-inf")

    def publish(self, *, state, command, telemetry) -> None:
        if state.time_s-self.last < self.period:
            return
        self.last = state.time_s
        print(
            f"t={state.time_s:6.2f}s {telemetry.handler}/{telemetry.active_skill} "
            f"safety={telemetry.safety_state} "
            f"roll/pitch={math.degrees(telemetry.roll_rad):+5.1f}/"
            f"{math.degrees(telemetry.pitch_rad):+5.1f}deg "
            f"vx={telemetry.measured_vx_m_s:+.2f}/"
            f"{telemetry.requested_vx_m_s:+.2f}m/s"
        )

    def close(self) -> None:
        pass
