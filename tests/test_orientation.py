import unittest
import numpy as np
from steadybot.control.orientation import quaternion_wxyz_to_rpy


class OrientationTests(unittest.TestCase):
    def test_identity_quaternion(self):
        roll, pitch, yaw = quaternion_wxyz_to_rpy(
            np.array([1.0, 0.0, 0.0, 0.0])
        )
        self.assertAlmostEqual(roll, 0.0)
        self.assertAlmostEqual(pitch, 0.0)
        self.assertAlmostEqual(yaw, 0.0)


if __name__ == "__main__":
    unittest.main()
