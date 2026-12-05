import unittest


class DiffDriveMathTests(unittest.TestCase):
    def test_yaw_rate_from_wheel_speeds(self):
        left_speed = 0.2
        right_speed = 0.3
        track_width = 0.25
        yaw_rate = (right_speed - left_speed) / track_width
        self.assertAlmostEqual(yaw_rate, 0.4)


if __name__ == "__main__":
    unittest.main()
