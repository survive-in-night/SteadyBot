import unittest
import numpy as np

from steadybot.control.contact_phase import ContactPhase, SupportContactObserver
from steadybot.domain.model import (
    BaseMotionState, ImuState, JointState, LegState, RobotState,
)
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


def robot_state(accel_z=9.81,hip=0.0,knee=0.0):
    wheel=JointState(0.0,0.0)
    leg=LegState(JointState(hip,0.0),JointState(knee,0.0),wheel)
    return RobotState(
        time_s=0.0,left=leg,right=leg,
        imu=ImuState(
            gyro_rad_s=np.zeros(3),
            accel_m_s2=np.array([0.0,0.0,accel_z]),
            orientation_wxyz=np.array([1.0,0.0,0.0,0.0]),
        ),
        base_motion=BaseMotionState(np.zeros(3),np.zeros(3)),
    )


class ContactPhaseV28Tests(unittest.TestCase):
    def setUp(self):
        c=JsonControllerConfigRepository().load(SOFT_CONFIG)
        self.obs=SupportContactObserver(
            config=c.contact_phase,
            upper_link_length_m=c.leg.balance.upper_link_length_m,
            lower_link_length_m=c.leg.balance.lower_link_length_m,
            upper_nominal_angle_rad=c.leg.balance.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=c.leg.balance.knee_nominal_relative_angle_rad,
        )

    def test_ground_stays_ground(self):
        out=None
        for _ in range(50):
            out=self.obs.update(state=robot_state(9.81),dt=.002)
        self.assertEqual(out.phase,ContactPhase.GROUND)
        self.assertGreater(out.ground_control_blend,.9)

    def test_free_fall_becomes_airborne(self):
        out=None
        for _ in range(80):
            out=self.obs.update(state=robot_state(0.0),dt=.002)
        self.assertEqual(out.phase,ContactPhase.AIRBORNE)
        self.assertEqual(out.ground_control_blend,0.0)

    def test_landing_is_not_instant_full_ground_authority(self):
        for _ in range(80):
            self.obs.update(state=robot_state(0.0),dt=.002)
        out=None
        for _ in range(120):
            out=self.obs.update(state=robot_state(12.0),dt=.002)
            if out.phase is ContactPhase.LANDING:
                break
        self.assertEqual(out.phase,ContactPhase.LANDING)
        self.assertLess(out.ground_control_blend,.5)

    def test_leg_extension_alone_does_not_declare_airborne(self):
        # Large joint motion with a supported IMU may reduce confidence but is
        # not sufficient for AIRBORNE by itself.
        out=None
        for _ in range(60):
            out=self.obs.update(state=robot_state(9.81,hip=.2,knee=-.2),dt=.002)
        self.assertNotEqual(out.phase,ContactPhase.AIRBORNE)


if __name__=="__main__":
    unittest.main()
