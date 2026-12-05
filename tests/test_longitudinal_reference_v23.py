import unittest

from steadybot.control.longitudinal_reference import (
    LongitudinalReferenceController,
)
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)


class T(unittest.TestCase):
    def setUp(self):
        config = JsonControllerConfigRepository().load(
            SOFT_CONFIG
        )
        self.ref = LongitudinalReferenceController(
            config.motion.profile
        )

    def test_stop_starts_from_measured_speed_and_generates_braking_accel(self):
        dt = 0.01

        for _ in range(40):
            self.ref.update(
                user_speed_m_s=0.35,
                measured_speed_m_s=0.30,
                dt=dt,
            )

        out = self.ref.update(
            user_speed_m_s=0.0,
            measured_speed_m_s=0.30,
            dt=dt,
        )

        self.assertTrue(
            out.braking_active
        )
        self.assertGreater(
            out.base_velocity_reference_m_s,
            0.0,
        )
        self.assertLessEqual(
            out.reference_accel_m_s2,
            0.0,
        )

    def test_hold_target_does_not_follow_after_capture(self):
        dt = 0.01

        # Startup hold captures current point.
        out = self.ref.update(
            user_speed_m_s=0.0,
            measured_speed_m_s=0.0,
            dt=dt,
        )

        target = out.hold_position_s_m

        # Artificial drift: target must stay fixed.
        for _ in range(50):
            out = self.ref.update(
                user_speed_m_s=0.0,
                measured_speed_m_s=0.05,
                dt=dt,
            )

        self.assertAlmostEqual(
            out.hold_position_s_m,
            target,
            places=12,
        )
        self.assertLess(
            out.raw_hold_position_error_m,
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
