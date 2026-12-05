import math
import unittest
import numpy as np

from steadybot.application.trajectory import Pose2D, TrajectoryFollower, Waypoint
from steadybot.control.neural.handler import NeuralMotionHandler
from steadybot.control.neural.observation import ObservationBuilder
from steadybot.control.neural.safety import ActionSafetyEnvelope, SafetyConfig
from steadybot.control.neural.scheduler import BehaviorManager, SchedulerConfig
from steadybot.domain.motion import (
    ActuatorId, BehaviorRequest, DEFAULT_MORPHOLOGY, JointId, MotionCommand, MotionSkill,
)
from steadybot.entrypoints.paths import MODEL_XML
from steadybot.infrastructure.mujoco.plant import MujocoPerturbableRobotPlant
from steadybot.training.adaptive_envs import (
    AdaptiveEnvironmentConfig, InsufficientGpuMemory, MemoryCalibration,
    calibration_from_probes, choose_environment_count,
)


class ConstantPolicy:
    def __init__(self, input_size, output):
        self.input_size = input_size
        self.output_size = len(output)
        self.output = np.asarray(output, np.float32)
        self.calls = 0

    def infer(self, observation):
        self.calls += 1
        return self.output.copy()


class MotionArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.state = MujocoPerturbableRobotPlant(MODEL_XML).read_state().runtime

    def test_morphology_has_common_lateral_hip_and_one_reserved_action(self):
        self.assertEqual(DEFAULT_MORPHOLOGY.action_size, 8)
        self.assertTrue(DEFAULT_MORPHOLOGY.joints[3].active)
        self.assertEqual(DEFAULT_MORPHOLOGY.joints[3].joint_id, JointId.LEFT_HIP_ROLL)
        self.assertTrue(DEFAULT_MORPHOLOGY.joints[7].active)
        self.assertEqual(DEFAULT_MORPHOLOGY.actuators[3].actuator_id, ActuatorId.HIP_ROLL_COMMON)
        self.assertFalse(DEFAULT_MORPHOLOGY.actuators[7].active)
        self.assertEqual(len(DEFAULT_MORPHOLOGY.schema_hash), 64)

    def test_observation_is_runtime_only_and_fixed_size(self):
        builder = ObservationBuilder(DEFAULT_MORPHOLOGY, 0.075)
        obs = builder.build(state=self.state, command=MotionCommand(),
                            previous_action=np.zeros(8))
        self.assertEqual(obs.shape, (45,))
        self.assertEqual(obs[20], 0.0)  # inactive left hip-roll velocity
        self.assertFalse(hasattr(self.state, "base_motion"))

    def test_runtime_observation_filters_imu_and_reset_clears_history(self):
        builder = ObservationBuilder(DEFAULT_MORPHOLOGY, 0.075)
        first = builder.build(
            state=self.state, command=MotionCommand(), previous_action=np.zeros(8)
        )
        original = self.state.imu.gyro_rad_s.copy()
        self.state.imu.gyro_rad_s[:] = original + 1.0
        second = builder.build(
            state=self.state, command=MotionCommand(), previous_action=np.zeros(8)
        )
        self.assertTrue(np.all(second[:3] > first[:3]))
        self.assertTrue(np.all(second[:3] < original + 1.0))
        builder.reset()
        reset = builder.build(
            state=self.state, command=MotionCommand(), previous_action=np.zeros(8)
        )
        np.testing.assert_allclose(reset[:3], original + 1.0)

    def test_safety_masks_and_slew_limits(self):
        safety = ActionSafetyEnvelope(
            DEFAULT_MORPHOLOGY,
            SafetyConfig(low_pass_new_weight=1.0, effort_slew_nm_s=10.0),
        )
        effort = safety.apply(np.ones(8), 0.02)
        self.assertGreater(effort[3], 0.0)
        self.assertEqual(effort[7], 0.0)
        self.assertLessEqual(float(np.max(effort)), 0.2+1e-6)

    def test_safety_latches_non_finite_output(self):
        safety = ActionSafetyEnvelope(DEFAULT_MORPHOLOGY)
        effort = safety.apply(np.full(8, np.nan), 0.02)
        self.assertEqual(safety.fault, "invalid_policy_output")
        np.testing.assert_allclose(effort, 0.0)

    def test_scheduler_brakes_before_stand(self):
        scheduler = BehaviorManager(SchedulerConfig(stand_dwell_s=0.1))
        skill = scheduler.update(request=BehaviorRequest.DRIVE, vx=.2, vy=0,
                                 yaw_rate=0, speed=.2, roll=0, pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.DRIVE)
        for _ in range(3):
            skill = scheduler.update(request=BehaviorRequest.STOP, vx=0, vy=0,
                                     yaw_rate=0, speed=.2, roll=0, pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.DRIVE)
        for _ in range(6):
            skill = scheduler.update(request=BehaviorRequest.STOP, vx=0, vy=0,
                                     yaw_rate=0, speed=0, roll=0, pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.STAND)

    def test_scheduler_jump_is_locked_and_edge_triggered(self):
        scheduler = BehaviorManager(SchedulerConfig(jump_min_duration_s=.1,
                                                     jump_max_duration_s=.2))
        for _ in range(11):
            skill = scheduler.update(request=BehaviorRequest.JUMP, vx=0, vy=0,
                                     yaw_rate=0, speed=0, roll=0, pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.STAND)
        # Held request does not immediately retrigger.
        skill = scheduler.update(request=BehaviorRequest.JUMP, vx=0, vy=0,
                                 yaw_rate=0, speed=0, roll=0, pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.STAND)

    def test_scheduler_fall_has_priority(self):
        scheduler = BehaviorManager(SchedulerConfig(fallen_dwell_s=.04))
        for _ in range(2):
            skill = scheduler.update(request=BehaviorRequest.DRIVE, vx=.4, vy=0,
                                     yaw_rate=0, speed=.2, roll=math.radians(70),
                                     pitch=0, dt=.02)
        self.assertEqual(skill, MotionSkill.GET_UP)

    def test_handler_preloads_and_shares_applied_previous_action(self):
        size = ObservationBuilder(DEFAULT_MORPHOLOGY, .075).size
        policies = {skill: ConstantPolicy(size, np.ones(8)) for skill in MotionSkill}
        handler = NeuralMotionHandler(morphology=DEFAULT_MORPHOLOGY,
                                      policies=policies)
        first = handler.update(command=MotionCommand(), state=self.state, dt=.002)
        for _ in range(8):
            handler.update(command=MotionCommand(), state=self.state, dt=.002)
        self.assertEqual(policies[MotionSkill.STAND].calls, 1)
        self.assertGreater(first.efforts_nm[ActuatorId.LEFT_HIP_PITCH], 0.0)
        self.assertGreater(first.efforts_nm[ActuatorId.HIP_ROLL_COMMON], 0.0)

    def test_trajectory_follower_outputs_only_local_motion(self):
        command = TrajectoryFollower().update(
            Pose2D(0, 0, 0), (Waypoint(1, 1, .4),)
        )
        self.assertEqual(command.behavior, BehaviorRequest.DRIVE)
        self.assertGreater(command.vx_m_s, 0.0)
        self.assertGreater(command.yaw_rate_rad_s, 0.0)
        self.assertFalse(hasattr(command, "waypoints"))

    def test_adaptive_environment_count_and_fixed_preflight(self):
        mib = 1024*1024
        calibration = MemoryCalibration(500*mib, 2*mib, 100*mib)
        adaptive = AdaptiveEnvironmentConfig(minimum_envs=8, maximum_envs=1000,
                                             alignment=8, headroom_mib=512)
        count = choose_environment_count(config=adaptive, calibration=calibration,
                                         total_bytes=4096*mib, free_bytes=4096*mib)
        self.assertEqual(count % 8, 0)
        fixed = AdaptiveEnvironmentConfig(enabled=False, num_envs=2000)
        with self.assertRaises(InsufficientGpuMemory):
            choose_environment_count(config=fixed, calibration=calibration,
                                     total_bytes=4096*mib, free_bytes=4096*mib)

    def test_memory_calibration_is_linear_and_conservative(self):
        result = calibration_from_probes(envs_a=16, peak_a=120,
                                         envs_b=32, peak_b=200)
        self.assertEqual(result.per_environment_bytes, 5)
        self.assertEqual(result.fixed_bytes, 40)


if __name__ == "__main__":
    unittest.main()
