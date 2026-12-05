import math
import unittest
from steadybot.control.orientation import wrap_angle_rad


class AngleWrapTests(unittest.TestCase):
    def test_wraps_over_pi(self):
        self.assertAlmostEqual(
            wrap_angle_rad(math.pi + 0.1),
            -math.pi + 0.1,
        )


if __name__ == '__main__':
    unittest.main()
