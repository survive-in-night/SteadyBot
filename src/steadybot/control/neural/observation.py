"""Runtime-only actor observations. No simulator truth or exteroception."""

from __future__ import annotations

import numpy as np

from steadybot.domain.motion import RobotMorphology, legacy_state_joints


class ObservationBuilder:
    def __init__(self, morphology: RobotMorphology, wheel_radius_m: float) -> None:
        self.morphology = morphology
        self.wheel_radius_m = float(wheel_radius_m)
        self.reset()

    def reset(self) -> None:
        self._filtered_gyro: np.ndarray | None = None
        self._filtered_accel: np.ndarray | None = None

    @staticmethod
    def _low_pass(raw, previous: np.ndarray | None, alpha: float) -> np.ndarray:
        value = np.asarray(raw, dtype=np.float32)
        return value.copy() if previous is None else (
            alpha * value + (1.0 - alpha) * previous
        ).astype(np.float32)

    @property
    def size(self) -> int:
        # gyro, accel, projected gravity, q, qd, mask, command, previous action,
        # and encoder-derived forward speed.
        return 3+3+3+2*self.morphology.action_size+self.morphology.action_size+3+self.morphology.action_size+1

    @staticmethod
    def _projected_gravity(q_wxyz) -> np.ndarray:
        w, x, y, z = (float(v) for v in q_wxyz)
        # World down expressed in body coordinates; yaw invariant.
        return np.asarray([
            2.0*(x*z-w*y),
            2.0*(y*z+w*x),
            1.0-2.0*(x*x+y*y),
        ], dtype=np.float32)

    def encoder_speed(self, state) -> float:
        # Sign is configurable later through morphology/calibration; this
        # convention matches the present MJCF joint axes.
        return float(-0.5*self.wheel_radius_m*(
            state.left.wheel.velocity_rad_s+state.right.wheel.velocity_rad_s
        ))

    def build(self, *, state, command, previous_action: np.ndarray) -> np.ndarray:
        # Match the causal 50 Hz filters used by the MJLab actor observations.
        self._filtered_gyro = self._low_pass(
            state.imu.gyro_rad_s, self._filtered_gyro, 1.0 - np.exp(-0.02 / 0.035)
        )
        self._filtered_accel = self._low_pass(
            state.imu.accel_m_s2, self._filtered_accel, 1.0 - np.exp(-0.02 / 0.080)
        )
        joints = legacy_state_joints(state)
        q = []
        qd = []
        for spec in self.morphology.joints:
            joint = joints.get(spec.joint_id)
            active = spec.active and joint is not None
            q.append(float(joint.position_rad) if active else 0.0)
            qd.append(float(joint.velocity_rad_s) if active else 0.0)
        observation = np.concatenate((
            self._filtered_gyro,
            self._filtered_accel,
            self._projected_gravity(state.imu.orientation_wxyz),
            np.asarray(q, dtype=np.float32),
            np.asarray(qd, dtype=np.float32),
            np.asarray(self.morphology.active_mask, dtype=np.float32),
            np.asarray([command.vx_m_s, command.vy_m_s, command.yaw_rate_rad_s], dtype=np.float32),
            np.asarray(previous_action, dtype=np.float32),
            np.asarray([self.encoder_speed(state)], dtype=np.float32),
        ))
        if observation.size != self.size:
            raise RuntimeError(f"observation schema mismatch: {observation.size} != {self.size}")
        return observation
