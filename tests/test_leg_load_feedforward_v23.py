import math,unittest
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository
from steadybot.control.leg_load_feedforward import LegLoadFeedforward
class T(unittest.TestCase):
 def setUp(self):
  c=JsonControllerConfigRepository().load(SOFT_CONFIG);self.ff=LegLoadFeedforward(c.leg)
 def test_neutral_static_load_matches_physical_order(self):
  t=self.ff.one_side(hip_rad=0,knee_rad=0,body_pitch_rad=0,longitudinal_accel_m_s2=0)
  self.assertAlmostEqual(t.hip_nm,0.0451,delta=0.015)
  self.assertAlmostEqual(t.knee_nm,0.462,delta=0.04)
 def test_forward_accel_changes_joint_load(self):
  a=self.ff.one_side(hip_rad=0,knee_rad=0,body_pitch_rad=0,longitudinal_accel_m_s2=0)
  b=self.ff.one_side(hip_rad=0,knee_rad=0,body_pitch_rad=0,longitudinal_accel_m_s2=1.0)
  self.assertNotAlmostEqual(a.hip_nm,b.hip_nm,places=4)
if __name__=='__main__':unittest.main()
