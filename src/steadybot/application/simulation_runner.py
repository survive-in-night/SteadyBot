"""High-level interactive simulation use-case."""
import time
from steadybot.domain.ports import (
    CommandSource, RobotController, RobotPlant, SimulationViewer, TelemetrySink
)


class SimulationRunner:
    def __init__(self, *, plant: RobotPlant, controller: RobotController,
                 commands: CommandSource, viewer: SimulationViewer,
                 telemetry: TelemetrySink) -> None:
        self._plant = plant
        self._controller = controller
        self._commands = commands
        self._viewer = viewer
        self._telemetry = telemetry

    def run(self) -> None:
        try:
            while self._viewer.is_open():
                wall_start = time.perf_counter()

                if self._commands.consume_reset_request():
                    self._plant.reset()
                    self._controller.reset()

                command = self._commands.current_command()
                state = self._plant.read_state()

                actuator_command, debug = self._controller.update(
                    command=command,
                    state=state.runtime,
                    dt=self._plant.timestep_s,
                )

                self._plant.apply_actuators(actuator_command)
                self._plant.step()

                self._telemetry.publish(
                    state=state,
                    command=command,
                    debug=debug,
                )

                self._viewer.sync()

                remaining = (
                    self._plant.timestep_s
                    - (time.perf_counter() - wall_start)
                )
                if remaining > 0.0:
                    time.sleep(remaining)
        finally:
            # Close durable logging first, then the viewer.
            self._telemetry.close()
            self._viewer.close()
