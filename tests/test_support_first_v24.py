import unittest

from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


class SupportCoordinationV29Tests(unittest.TestCase):
    def test_multiplicative_support_gate_is_removed(self):
        config = JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.assertFalse(hasattr(config.motion, "support_min_motion_scale"))
        self.assertFalse(hasattr(config.motion, "support_ready_error_zero_m"))

    def test_support_motion_has_physical_slew_limit(self):
        config = JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.assertGreater(config.leg.balance.support_target_slew_m_s, 0.0)


if __name__ == "__main__":
    unittest.main()
