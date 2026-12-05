import unittest

from steadybot.control.config import (
    JointTorqueControlConfig,
)
from steadybot.control.joint_torque import (
    JointTorqueController,
)


class JointTorqueV26Tests(unittest.TestCase):
    def test_normal_limit_softens_command(self):
        controller = JointTorqueController(
            JointTorqueControlConfig(
                normal_limit_nm=1.5,
                max_possible_nm=4.0,
                slew_rate_nm_s=10000.0,
            )
        )

        result = controller.update(
            requested_nm=3.0,
            dt=0.01,
        )

        self.assertAlmostEqual(
            result.commanded_nm,
            1.5,
        )
        self.assertTrue(
            result.normal_limit_active
        )

    def test_slew_limit_prevents_torque_step(self):
        controller = JointTorqueController(
            JointTorqueControlConfig(
                normal_limit_nm=2.0,
                max_possible_nm=4.0,
                slew_rate_nm_s=10.0,
            )
        )

        result = controller.update(
            requested_nm=2.0,
            dt=0.01,
        )

        self.assertAlmostEqual(
            result.commanded_nm,
            0.1,
        )
        self.assertTrue(
            result.slew_limit_active
        )

    def test_hard_max_is_never_exceeded(self):
        controller = JointTorqueController(
            JointTorqueControlConfig(
                normal_limit_nm=4.0,
                max_possible_nm=4.0,
                slew_rate_nm_s=10000.0,
            )
        )

        result = controller.update(
            requested_nm=100.0,
            dt=0.01,
        )

        self.assertLessEqual(
            abs(
                result.commanded_nm
            ),
            4.0,
        )


if __name__ == "__main__":
    unittest.main()
