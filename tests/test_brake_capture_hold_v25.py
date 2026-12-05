import unittest

from steadybot.control.longitudinal_reference import (
    LongitudinalReferenceController,
)
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)


class BrakeCaptureHoldV25Tests(unittest.TestCase):
    def setUp(self):
        config = (
            JsonControllerConfigRepository()
            .load(SOFT_CONFIG)
        )

        self.reference = (
            LongitudinalReferenceController(
                config.motion.profile
            )
        )

    def test_position_feedback_is_zero_during_braking(self):
        dt = 0.01

        # Establish DRIVE.
        for _ in range(50):
            self.reference.update(
                user_speed_m_s=0.35,
                measured_speed_m_s=0.30,
                dt=dt,
            )

        # First STOP tick.
        out = self.reference.update(
            user_speed_m_s=0.0,
            measured_speed_m_s=0.30,
            dt=dt,
        )

        self.assertTrue(
            out.braking_active
        )
        self.assertFalse(
            out.hold_active
        )
        self.assertEqual(
            out.hold_velocity_correction_m_s,
            0.0,
        )
        self.assertEqual(
            out.raw_hold_position_error_m,
            0.0,
        )

    def test_actual_position_is_captured_only_after_physical_stop(self):
        dt = 0.01

        for _ in range(50):
            self.reference.update(
                user_speed_m_s=0.35,
                measured_speed_m_s=0.30,
                dt=dt,
            )

        # Brake for a while while still physically moving.
        for _ in range(80):
            out = self.reference.update(
                user_speed_m_s=0.0,
                measured_speed_m_s=0.15,
                dt=dt,
            )

        self.assertFalse(
            out.hold_active
        )

        # Let both reference and actual speed settle.
        captured = None

        for _ in range(200):
            captured = self.reference.update(
                user_speed_m_s=0.0,
                measured_speed_m_s=0.01,
                dt=dt,
            )

            if captured.hold_active:
                break

        self.assertIsNotNone(
            captured
        )
        self.assertTrue(
            captured.hold_active
        )
        self.assertFalse(
            captured.braking_active
        )

        # The captured target is the current measured odometry, so initial
        # position error at the moment of capture is essentially zero.
        self.assertAlmostEqual(
            captured.raw_hold_position_error_m,
            0.0,
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
