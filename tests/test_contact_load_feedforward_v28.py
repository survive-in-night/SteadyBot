import unittest

from steadybot.control.leg_load_feedforward import LegLoadFeedforward
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


class ContactLoadFeedforwardV28Tests(unittest.TestCase):
    def test_fixed_base_load_feedforward_fades_to_zero_in_free_flight(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        ff=LegLoadFeedforward(c.leg)

        ground=ff.one_side(
            hip_rad=0.0,knee_rad=0.0,body_pitch_rad=0.0,
            longitudinal_accel_m_s2=.5,contact_scale=1.0,
        )
        air=ff.one_side(
            hip_rad=0.0,knee_rad=0.0,body_pitch_rad=0.0,
            longitudinal_accel_m_s2=.5,contact_scale=0.0,
        )

        self.assertGreater(abs(ground.knee_nm),.1)
        self.assertAlmostEqual(air.hip_nm,0.0,places=9)
        self.assertAlmostEqual(air.knee_nm,0.0,places=9)


if __name__=="__main__":
    unittest.main()
