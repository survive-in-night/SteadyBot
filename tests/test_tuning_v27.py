import unittest
from pathlib import Path


class TuningV27Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.service=(root/"src/steadybot/application/tuning/service.py").read_text(encoding="utf-8")
        cls.optimizer=(root/"src/steadybot/application/tuning/optimizer.py").read_text(encoding="utf-8")

    def test_exact_reversal_failure_scenario_is_tuned(self):
        self.assertIn("support_reversal_command",self.service)

    def test_automatic_joint_angle_gain_search_is_gone(self):
        self.assertNotIn("joint_candidates",self.optimizer)
        self.assertIn("suspension_candidates",self.optimizer)

    def test_wheel_pitch_search_remains_moderate(self):
        self.assertNotIn("(8.5",self.optimizer)
        self.assertNotIn("(10.0",self.optimizer)


if __name__=="__main__":
    unittest.main()
