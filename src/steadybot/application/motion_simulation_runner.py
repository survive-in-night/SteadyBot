"""Simulation loop using the handler-neutral motion interface."""

from __future__ import annotations

import time


class MotionSimulationRunner:
    def __init__(self, *, plant, handler, commands, viewer, telemetry) -> None:
        self.plant = plant
        self.handler = handler
        self.commands = commands
        self.viewer = viewer
        self.telemetry = telemetry

    def run(self) -> None:
        try:
            while self.viewer.is_open():
                wall_start = time.perf_counter()
                if self.commands.consume_reset_request():
                    self.plant.reset()
                    self.handler.reset()
                state = self.plant.read_state()
                command = self.commands.current_motion_command()
                result = self.handler.update(
                    command=command, state=state.runtime, dt=self.plant.timestep_s
                )
                self.plant.apply_actuators(result.to_legacy_actuator_command())
                self.plant.step()
                self.telemetry.publish(state=state, command=command,
                                       telemetry=result.telemetry)
                self.viewer.sync()
                remaining = self.plant.timestep_s-(time.perf_counter()-wall_start)
                if remaining > 0.0:
                    time.sleep(remaining)
        finally:
            self.telemetry.close()
            self.viewer.close()
