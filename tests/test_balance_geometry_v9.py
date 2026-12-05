import math
import unittest
from pathlib import Path

from steadybot.analysis.balance_geometry import StaticBalanceGeometryAnalyzer


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / 'models' / 'steadybot_two_link_wheel_legs.xml'


class BalanceGeometryV9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = StaticBalanceGeometryAnalyzer(XML).analyze()

    def test_com_is_above_wheel_axle(self):
        # The robot must actually be an inverted pendulum.
        self.assertGreater(self.report.height_above_axle_m, 0.05)

    def test_com_is_not_at_wheel_axle(self):
        # Explicitly guards against the exact suspected modeling mistake.
        self.assertGreater(self.report.distance_from_axle_m, 0.05)

    def test_neutral_pose_projects_com_near_axle_line(self):
        # Horizontal alignment is desirable at the intended stationary pose.
        self.assertLess(abs(self.report.forward_offset_m), 0.001)

    def test_static_trim_is_near_zero(self):
        self.assertLess(
            abs(math.degrees(self.report.static_trim_pitch_rad)),
            0.5,
        )


if __name__ == '__main__':
    unittest.main()
