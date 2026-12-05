import unittest
import numpy as np

from steadybot.control.balance_drive import BalanceDriveController
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)
from steadybot.domain.model import (
    BaseMotionState,
    ImuState,
    JointState,
    LegState,
    RobotState,
)


def state():
    joint = JointState(0.0, 0.0)
    leg = LegState(joint, joint, joint)

    return RobotState(
        0.0,
        leg,
        leg,
        ImuState(
            np.zeros(3),
            np.zeros(3),
            np.array([1.0, 0.0, 0.0, 0.0]),
        ),
        BaseMotionState(
            np.zeros(3),
            np.zeros(3),
        ),
    )


class PhysicalAccelerationMappingV24Tests(unittest.TestCase):
    def test_supported_acceleration_drives_torque_and_support_consistently(self):
        c = JsonControllerConfigRepository().load(
            SOFT_CONFIG
        )
        controller = BalanceDriveController(
            c.balance,
            c.motion,
            c.contact_phase,
        )

        # Pretend the leg geometry already tracks the rearward support required
        # for forward acceleration, so support readiness is near one.
        measured_support = -0.010

        output = None

        for _ in range(100):
            output = controller.update(
                desired_speed_m_s=0.4,
                desired_yaw_rate_rad_s=0.0,
                measured_forward_speed_m_s=0.1,
                raw_encoder_speed_m_s=0.1,
                measured_axle_shift_m=measured_support,
                ground_control_blend=1.0,
                airborne_mode=False,
                state=state(),
                dt=0.002,
            )

        _, _, support, applied_accel, debug = output

        self.assertGreater(
            applied_accel,
            0.0,
        )
        self.assertLess(
            support,
            0.0,
        )
        self.assertGreater(
            debug.support_readiness,
            0.5,
        )

        # v29 reports the coupled LQI longitudinal contribution, including
        # acceleration feed-forward.  It is no longer the output of an
        # independent acceleration PI loop.
        self.assertTrue(np.isfinite(debug.requested_motion_wheel_torque_nm))
        self.assertGreater(debug.lqi_accel_feedforward_torque_nm, 0.0)


if __name__ == "__main__":
    unittest.main()
