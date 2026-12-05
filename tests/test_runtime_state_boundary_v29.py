import unittest

from steadybot.entrypoints.paths import MODEL_XML
from steadybot.infrastructure.mujoco.plant import MujocoPerturbableRobotPlant


class RuntimeStateBoundaryV29Tests(unittest.TestCase):
    def test_runtime_view_excludes_simulation_truth(self):
        state = MujocoPerturbableRobotPlant(MODEL_XML).read_state()
        self.assertFalse(hasattr(state.runtime, "base_motion"))
        self.assertTrue(hasattr(state, "base_motion"))


if __name__ == "__main__":
    unittest.main()
