"""Fan telemetry out to several sinks (console + CSV, for example)."""
from __future__ import annotations
from steadybot.domain.model import ControllerDebug, RobotState, UserCommand


class CompositeTelemetrySink:
    def __init__(self, *sinks) -> None:
        self._sinks = sinks

    def publish(self, *, state: RobotState, command: UserCommand,
                debug: ControllerDebug) -> None:
        for sink in self._sinks:
            sink.publish(state=state, command=command, debug=debug)

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()
