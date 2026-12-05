import unittest
from pathlib import Path


class NoSupportGateV29Tests(unittest.TestCase):
    def test_runtime_no_longer_scales_wheel_torque_by_support_readiness(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "src/steadybot/control/balance_drive.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("def _support_readiness", source)
        self.assertIn("readiness = 1.0", source)


if __name__ == "__main__":
    unittest.main()
