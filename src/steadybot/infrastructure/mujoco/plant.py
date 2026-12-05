"""MuJoCo physics adapters with explicit physics-integrity separation.

`MujocoInteractiveRobotPlant`
    Used by the viewer/application.
    It has NO pose-editing API.
    qpos/qvel may change only through mj_step() or an explicit reset().

`MujocoPerturbableRobotPlant`
    Used only by headless bootstrap/auto tuning.
    It may set ONE initial base pitch at simulation time 0.

This split exists specifically so interactive balance cannot secretly rotate
or teleport the chassis by writing its freejoint quaternion.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from steadybot.domain.model import (
    ActuatorCommand,
    BaseMotionState,
    ImuState,
    JointState,
    LegState,
    RobotState,
)


class PhysicsIntegrityError(RuntimeError):
    """Interactive qpos/qvel changed outside a legal MuJoCo transition."""


class _MujocoPlantCore:
    ACTUATOR_NAMES = {
        "left_hip": "left_hip_motor",
        "left_knee": "left_knee_motor",
        "left_wheel": "left_wheel_motor",
        "hip_roll_common": "hip_roll_common_motor",
        "right_hip": "right_hip_motor",
        "right_knee": "right_knee_motor",
        "right_wheel": "right_wheel_motor",
    }

    def __init__(self, model_xml: str | Path) -> None:
        self.model_xml = Path(model_xml)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_xml))
        self.data = mujoco.MjData(self.model)

        self._actuator_ids = {
            logical: self.model.actuator(xml_name).id
            for logical, xml_name in self.ACTUATOR_NAMES.items()
        }

        # Computes kinematics/sensors for the initial state.
        # It does not advance physical time.
        mujoco.mj_forward(self.model, self.data)

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    def _sensor(self, name: str) -> np.ndarray:
        return np.asarray(
            self.data.sensor(name).data,
            dtype=float,
        ).copy()

    def _joint_state(self, prefix: str) -> JointState:
        return JointState(
            position_rad=float(
                self._sensor(f"{prefix}_position")[0]
            ),
            velocity_rad_s=float(
                self._sensor(f"{prefix}_velocity")[0]
            ),
        )

    def read_state(self) -> RobotState:
        return RobotState(
            time_s=float(self.data.time),
            left=LegState(
                hip=self._joint_state("left_hip"),
                knee=self._joint_state("left_knee"),
                wheel=self._joint_state("left_wheel"),
                hip_roll=self._joint_state("left_hip_roll"),
            ),
            right=LegState(
                hip=self._joint_state("right_hip"),
                knee=self._joint_state("right_knee"),
                wheel=self._joint_state("right_wheel"),
                hip_roll=self._joint_state("right_hip_roll"),
            ),
            imu=ImuState(
                gyro_rad_s=self._sensor("imu_gyro"),
                accel_m_s2=self._sensor("imu_accel"),
                orientation_wxyz=self._sensor("imu_orientation"),
            ),
            base_motion=BaseMotionState(
                position_world_m=self._sensor(
                    "base_world_position"
                ),
                linear_velocity_world_m_s=self._sensor(
                    "base_world_linear_velocity"
                ),
            ),
        )

    def _write_ctrl_only(self, command: ActuatorCommand) -> None:
        """Write named motor torques to data.ctrl and nothing else."""

        values = {
            "left_hip": command.left_hip_nm,
            "left_knee": command.left_knee_nm,
            "left_wheel": command.left_wheel_nm,
            "hip_roll_common": command.hip_roll_common_nm,
            "right_hip": command.right_hip_nm,
            "right_knee": command.right_knee_nm,
            "right_wheel": command.right_wheel_nm,
        }

        for logical, torque_nm in values.items():
            self.data.ctrl[
                self._actuator_ids[logical]
            ] = float(torque_nm)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)


class MujocoInteractiveRobotPlant(_MujocoPlantCore):
    """Interactive plant: motor torques in, MuJoCo physics out.

    Deliberately does NOT define `set_base_pitch`.
    """

    def __init__(self, model_xml: str | Path) -> None:
        super().__init__(model_xml)
        self._remember_legal_state()

    def _remember_legal_state(self) -> None:
        self._expected_qpos = self.data.qpos.copy()
        self._expected_qvel = self.data.qvel.copy()
        self._expected_time = float(self.data.time)

    def _assert_not_directly_edited(self, operation: str) -> None:
        if not np.array_equal(
            self.data.qpos,
            self._expected_qpos,
        ):
            delta = float(
                np.max(
                    np.abs(
                        self.data.qpos
                        - self._expected_qpos
                    )
                )
            )
            raise PhysicsIntegrityError(
                f"qpos changed outside mj_step/reset before {operation}; "
                f"max |Δqpos|={delta:.6g}. "
                "Direct body rotation/teleport is forbidden."
            )

        if not np.array_equal(
            self.data.qvel,
            self._expected_qvel,
        ):
            delta = float(
                np.max(
                    np.abs(
                        self.data.qvel
                        - self._expected_qvel
                    )
                )
            )
            raise PhysicsIntegrityError(
                f"qvel changed outside mj_step/reset before {operation}; "
                f"max |Δqvel|={delta:.6g}."
            )

        if float(self.data.time) != self._expected_time:
            raise PhysicsIntegrityError(
                f"simulation time changed outside mj_step/reset before "
                f"{operation}."
            )

    def read_state(self) -> RobotState:
        self._assert_not_directly_edited("read_state")
        return super().read_state()

    def apply_actuators(self, command: ActuatorCommand) -> None:
        self._assert_not_directly_edited("apply_actuators")

        qpos_before = self.data.qpos.copy()
        qvel_before = self.data.qvel.copy()

        # This is the ONLY controller write:
        # six scalar motor torques -> data.ctrl.
        self._write_ctrl_only(command)

        if not np.array_equal(qpos_before, self.data.qpos):
            raise PhysicsIntegrityError(
                "apply_actuators changed qpos; expected data.ctrl-only write."
            )

        if not np.array_equal(qvel_before, self.data.qvel):
            raise PhysicsIntegrityError(
                "apply_actuators changed qvel; expected data.ctrl-only write."
            )

    def step(self) -> None:
        self._assert_not_directly_edited("mj_step")

        before_time = float(self.data.time)

        # Normal pose evolution happens HERE, in the MuJoCo dynamics engine.
        mujoco.mj_step(self.model, self.data)

        expected_time = before_time + self.timestep_s

        if not np.isclose(
            float(self.data.time),
            expected_time,
            rtol=0.0,
            atol=1e-12,
        ):
            raise PhysicsIntegrityError(
                "mj_step did not advance one configured physics timestep."
            )

        self._remember_legal_state()

    def reset(self) -> None:
        # Pressing R intentionally restarts the whole simulation.
        super().reset()
        self._remember_legal_state()


class MujocoPerturbableRobotPlant(_MujocoPlantCore):
    """Headless-only plant for bootstrap and tuning experiments."""

    def __init__(self, model_xml: str | Path) -> None:
        super().__init__(model_xml)
        self._has_stepped = False

    def apply_actuators(self, command: ActuatorCommand) -> None:
        self._write_ctrl_only(command)

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self._has_stepped = True

    def reset(self) -> None:
        super().reset()
        self._has_stepped = False

    def set_base_pitch(self, pitch_rad: float) -> None:
        """Set a test rollout's INITIAL pitch once, before physics starts."""

        if self._has_stepped or float(self.data.time) != 0.0:
            raise RuntimeError(
                "set_base_pitch is initial-condition-only and cannot be "
                "called after mj_step."
            )

        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "base_free",
        )
        address = int(
            self.model.jnt_qposadr[joint_id]
        )

        half = 0.5 * float(pitch_rad)

        # One-time initial-condition quaternion.
        self.data.qpos[
            address + 3: address + 7
        ] = [
            math.cos(half),
            0.0,
            math.sin(half),
            0.0,
        ]

        # Begin the rollout from rest.
        self.data.qvel[:] = 0.0

        # Recompute sensors/kinematics without advancing time.
        mujoco.mj_forward(self.model, self.data)


# No legacy compatibility alias is provided on purpose:
# stale code must fail instead of silently choosing the wrong role.
