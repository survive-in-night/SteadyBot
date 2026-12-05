import math
import unittest
from dataclasses import replace

import numpy as np

from steadybot.control.leg_kinematics import TwoLinkLegKinematics
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)


class CartesianLegV27Tests(unittest.TestCase):
    def test_neutral_jacobian_has_two_cartesian_rows(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        b=c.leg.balance
        k=TwoLinkLegKinematics(
            upper_length_m=b.upper_link_length_m,
            lower_length_m=b.lower_link_length_m,
            upper_nominal_angle_rad=b.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=b.knee_nominal_relative_angle_rad,
        )
        J=k.jacobian(0.0,0.0)
        self.assertEqual(J.shape,(2,2))
        self.assertGreater(abs(J[0,0]),.10)
        self.assertGreater(abs(J[1,1]),.05)

    def test_task_space_has_vertical_damping(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.assertGreater(c.leg.task_space.z_damping_n_s_m,0.0)
        self.assertGreater(c.leg.task_space.x_damping_n_s_m,0.0)

    def test_soft_stops_start_inside_mjcf_hard_limits(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.assertLess(
            c.leg.task_space.hip_soft_max_rad,
            c.leg.hip_max_rad,
        )
        self.assertLess(
            c.leg.knee_min_rad,
            c.leg.task_space.knee_soft_min_rad,
        )
        self.assertLess(c.leg.task_space.knee_soft_max_rad, c.leg.knee_max_rad)


if __name__=="__main__":
    unittest.main()
