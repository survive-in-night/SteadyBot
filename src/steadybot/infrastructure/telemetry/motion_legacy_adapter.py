"""Feeds existing rich PID telemetry through the new motion runner."""

from steadybot.domain.model import UserCommand


class LegacyPidTelemetryAdapter:
    def __init__(self, sink) -> None:
        self.sink = sink

    def publish(self, *, state, command, telemetry) -> None:
        debug = telemetry.details.get("legacy_debug")
        if debug is None:
            raise TypeError("legacy PID telemetry is unavailable")
        self.sink.publish(
            state=state,
            command=UserCommand(
                forward_speed_m_s=command.vx_m_s,
                yaw_rate_rad_s=command.yaw_rate_rad_s,
            ),
            debug=debug,
        )

    def close(self) -> None:
        self.sink.close()
