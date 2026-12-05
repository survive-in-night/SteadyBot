import unittest
from steadybot.control.config import PIDConfig
from steadybot.control.pid import PIDController


class PIDZeroScaleTests(unittest.TestCase):
    def test_disabled_pi_does_not_wind_up(self):
        pid = PIDController(PIDConfig(
            kp=1.0, ki=1.0, kd=0.0,
            output_limit=100.0, integral_limit=100.0,
        ))

        for _ in range(100):
            self.assertEqual(
                pid.update(
                    target=10.0,
                    measurement=0.0,
                    dt=0.01,
                    gain_scale=0.0,
                ),
                0.0,
            )

        # If integral had secretly accumulated, this would be far above 1.0.
        output = pid.update(
            target=1.0,
            measurement=0.0,
            dt=0.01,
            gain_scale=1.0,
        )
        self.assertLess(output, 1.1)


if __name__ == "__main__":
    unittest.main()
