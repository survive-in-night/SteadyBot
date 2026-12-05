import unittest
import numpy as np

from steadybot.control.forward_velocity_estimator import ForwardVelocityEstimator
from steadybot.domain.model import BaseMotionState,ImuState,JointState,LegState,RobotState
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


def state(accel):
    j=JointState(0.0,0.0)
    leg=LegState(j,j,j)
    return RobotState(
        0.0,leg,leg,
        ImuState(np.zeros(3),np.asarray(accel,dtype=float),np.array([1.,0.,0.,0.])),
        BaseMotionState(np.zeros(3),np.zeros(3)),
    )


class ImuAccelerationCompensationV28Tests(unittest.TestCase):
    def setUp(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.e=ForwardVelocityEstimator(
            wheel_radius_m=c.balance.wheel_radius_m,
            upper_link_length_m=c.leg.balance.upper_link_length_m,
            lower_link_length_m=c.leg.balance.lower_link_length_m,
            upper_nominal_angle_rad=c.leg.balance.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=c.leg.balance.knee_nominal_relative_angle_rad,
            config=c.motion.observer,
        )

    def test_supported_rest_specific_force_becomes_zero_linear_acceleration(self):
        self.assertAlmostEqual(
            self.e._imu_forward_accel(state([0.0,0.0,9.81])),
            0.0,places=8,
        )

    def test_forward_specific_force_maps_to_forward_acceleration(self):
        self.assertAlmostEqual(
            self.e._imu_forward_accel(state([1.0,0.0,9.81])),
            1.0,places=8,
        )

    def test_ballistic_freefall_has_zero_forward_acceleration(self):
        self.assertAlmostEqual(
            self.e._imu_forward_accel(state([0.0,0.0,0.0])),
            0.0,places=8,
        )


if __name__=='__main__':
    unittest.main()
