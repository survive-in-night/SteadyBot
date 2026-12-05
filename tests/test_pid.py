import unittest
from steadybot.control.config import PIDConfig
from steadybot.control.pid import PIDController


class PIDTests(unittest.TestCase):
    def test_output_limit(self):
        pid = PIDController(PIDConfig(
            kp=100.0, ki=0.0, kd=0.0,
            output_limit=2.0, integral_limit=1.0,
        ))
        self.assertEqual(
            pid.update(target=10.0, measurement=0.0, dt=0.01),
            2.0,
        )

    def test_zero_error_for_p_only(self):
        pid = PIDController(PIDConfig(
            kp=1.0, ki=0.0, kd=0.0,
            output_limit=10.0, integral_limit=1.0,
        ))
        self.assertAlmostEqual(
            pid.update(target=3.0, measurement=3.0, dt=0.01),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
