import unittest
import numpy as np

from steadybot.control.sagittal_lqi import SagittalLQIController
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


class SagittalLQIV29Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = JsonControllerConfigRepository().load(SOFT_CONFIG).motion.lqi

    def test_physical_model_is_controllable_and_closed_loop_stable(self):
        controller = SagittalLQIController(self.config, dt_s=0.002)
        A, B = controller._continuous_model(self.config)
        Ad, Bd = np.eye(4)+0.002*A, 0.002*B
        controllability = np.hstack([Bd, Ad@Bd, Ad@Ad@Bd, Ad@Ad@Ad@Bd])
        self.assertEqual(np.linalg.matrix_rank(controllability), 4)
        self.assertLess(max(abs(np.linalg.eigvals(Ad-Bd@controller.K[None, :]))), 1.0)

    def test_speed_command_does_not_create_pitch_reference(self):
        controller = SagittalLQIController(self.config, dt_s=0.002)
        output = controller.update(
            pitch_rad=0.0, pitch_rate_rad_s=0.0,
            measured_velocity_m_s=0.0, reference_velocity_m_s=0.5,
            reference_accel_m_s2=0.0, ground_blend=1.0,
            torque_limit_nm=1.8, hold_active=False,
            braking_active=False, dt=0.002,
        )
        self.assertEqual(output.attitude_torque_nm, 0.0)
        self.assertNotEqual(output.longitudinal_torque_nm, 0.0)


if __name__ == "__main__":
    unittest.main()
