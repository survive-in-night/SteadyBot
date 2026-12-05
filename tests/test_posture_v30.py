import math
import unittest

import mujoco

from steadybot.control.leg_kinematics import TwoLinkLegKinematics
from steadybot.control.leg_posture import ConstrainedLegPosture
from steadybot.control.sagittal_lqi import SagittalLQIController
from steadybot.entrypoints.paths import MODEL_XML, SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


class PostureV30Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = JsonControllerConfigRepository().load(SOFT_CONFIG)

    def test_asymmetric_hard_ranges_and_track(self):
        model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        self.assertEqual(tuple(round(math.degrees(x)) for x in model.joint("left_hip_joint").range), (-20, 30))
        self.assertEqual(tuple(round(math.degrees(x)) for x in model.joint("left_knee_joint").range), (-62, 26))
        center = (model.body("left_hip_roll_carrier").pos[1]
                  + model.body("left_upper_leg").pos[1]
                  + model.geom("left_wheel_geom").pos[1])
        self.assertAlmostEqual(2.0*center, 0.264, places=9)

    def test_real_lateral_clearance_is_two_mm(self):
        model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        clearance = (model.body("left_hip_roll_carrier").pos[1]
                     + model.body("left_upper_leg").pos[1]
                     - model.geom("left_lower_link_geom").size[0]
                     - model.geom("base_collision").size[1])
        self.assertGreaterEqual(clearance, 0.002-1e-9)

    def test_hip_28_has_analytical_knee_solution(self):
        b = self.c.leg.balance
        kin = TwoLinkLegKinematics(
            upper_length_m=b.upper_link_length_m,
            lower_length_m=b.lower_link_length_m,
            upper_nominal_angle_rad=b.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=b.knee_nominal_relative_angle_rad,
        )
        posture = ConstrainedLegPosture(self.c.leg, kin)
        target = None
        for _ in range(2500):
            target = posture.update(
                requested_hip_rad=math.radians(28), knee_bias_rad=0.0,
                support_shift_m=0.0, dt=0.002,
            )
        self.assertAlmostEqual(math.degrees(target.feasible_hip_rad), 28.0, places=3)
        self.assertGreaterEqual(target.auto_knee_rad, self.c.leg.task_space.knee_soft_min_rad)
        self.assertAlmostEqual(target.target_x_m, kin.neutral_x_m, places=9)

    def test_all_posture_lqi_nodes_are_finite(self):
        lqi = SagittalLQIController(self.c.motion.lqi, dt_s=0.002)
        self.assertEqual(len(lqi._gains), 7)
        self.assertTrue(all(math.isfinite(float(x)) for row in lqi._gains for x in row))


if __name__ == "__main__":
    unittest.main()
