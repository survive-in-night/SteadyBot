"""Print names from a compiled MjModel to verify XML/Python connectors."""
from pathlib import Path
import mujoco


class MujocoModelInspector:
    def __init__(self, model_xml: str | Path) -> None:
        self._model = mujoco.MjModel.from_xml_path(str(model_xml))

    def _section(self, title: str, obj_type, count: int) -> None:
        print(f"\n{title}")
        for object_id in range(count):
            name = mujoco.mj_id2name(
                self._model, obj_type, object_id
            )
            print(f"  [{object_id:2d}] {name}")

    def print_report(self) -> None:
        self._section("JOINTS", mujoco.mjtObj.mjOBJ_JOINT, self._model.njnt)
        self._section("ACTUATORS", mujoco.mjtObj.mjOBJ_ACTUATOR, self._model.nu)
        self._section("SENSORS", mujoco.mjtObj.mjOBJ_SENSOR, self._model.nsensor)
        self._section("BODIES", mujoco.mjtObj.mjOBJ_BODY, self._model.nbody)
