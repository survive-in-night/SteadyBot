import unittest

from steadybot.application.tuning.optimizer import scale_active_pid_terms
from steadybot.control.config import PIDConfig


class DisabledPidTermsTests(unittest.TestCase):
    def test_pattern_tuner_preserves_zero_i(self):
        pid = PIDConfig(
            kp=6.0,
            ki=0.0,
            kd=1.0,
            output_limit=2.0,
            integral_limit=0.0,
        )

        changed = scale_active_pid_terms(
            pid,
            kp_scale=1.2,
            ki_scale=5.0,
            kd_scale=0.8,
        )

        self.assertEqual(changed.ki, 0.0)


if __name__ == "__main__":
    unittest.main()
