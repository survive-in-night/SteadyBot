import ast
import unittest
from pathlib import Path


class PhysicsIntegrityArchitectureV15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]

        cls.plant_path = (
            root
            / "src"
            / "steadybot"
            / "infrastructure"
            / "mujoco"
            / "plant.py"
        )
        cls.plant_source = cls.plant_path.read_text(encoding="utf-8")
        cls.plant_tree = ast.parse(cls.plant_source)

        cls.run_source = (
            root
            / "src"
            / "steadybot"
            / "entrypoints"
            / "run_sim.py"
        ).read_text(encoding="utf-8")

    @classmethod
    def _class(cls, name: str):
        for node in cls.plant_tree.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return node
        raise AssertionError(f"class {name} not found")

    def test_interactive_plant_has_no_set_base_pitch_method(self):
        node = self._class("MujocoInteractiveRobotPlant")
        methods = {
            item.name
            for item in node.body
            if isinstance(item, ast.FunctionDef)
        }
        self.assertNotIn("set_base_pitch", methods)

    def test_only_headless_plant_defines_set_base_pitch(self):
        node = self._class("MujocoPerturbableRobotPlant")
        methods = {
            item.name
            for item in node.body
            if isinstance(item, ast.FunctionDef)
        }
        self.assertIn("set_base_pitch", methods)

    def test_interactive_entrypoint_uses_protected_plant(self):
        self.assertIn(
            "plant = MujocoInteractiveRobotPlant(MODEL_XML)",
            self.run_source,
        )

    def test_interactive_entrypoint_has_no_headless_bootstrap(self):
        self.assertNotIn(
            "plant_factory=lambda: MujocoPerturbableRobotPlant(MODEL_XML)",
            self.run_source,
        )

    def test_interactive_actuator_method_does_not_write_qpos_or_qvel(self):
        node = self._class("MujocoInteractiveRobotPlant")
        method = next(
            item
            for item in node.body
            if isinstance(item, ast.FunctionDef)
            and item.name == "apply_actuators"
        )

        source = ast.get_source_segment(
            self.plant_source,
            method,
        )

        self.assertIn("_write_ctrl_only(command)", source)
        self.assertNotIn("self.data.qpos[", source)
        self.assertNotIn("self.data.qvel[", source)

    def test_interactive_step_calls_mj_step(self):
        node = self._class("MujocoInteractiveRobotPlant")
        method = next(
            item
            for item in node.body
            if isinstance(item, ast.FunctionDef)
            and item.name == "step"
        )

        source = ast.get_source_segment(
            self.plant_source,
            method,
        )

        self.assertIn("mujoco.mj_step", source)


if __name__ == "__main__":
    unittest.main()
