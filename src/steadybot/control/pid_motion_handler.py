"""Adapter preserving the revision-30 controller as an independent handler."""

from __future__ import annotations

from steadybot.control.orientation import quaternion_wxyz_to_rpy
from steadybot.control.robot_controller import CompositeRobotController
from steadybot.domain.model import UserCommand
from steadybot.domain.motion import (
    ActuatorId,
    MotionCommand,
    MotionResult,
    MotionSkill,
    MotionTelemetry,
)


class PidMotionHandler:
    """Legacy PID/LQI implementation behind the common motion boundary."""

    def __init__(self, config) -> None:
        self._controller = CompositeRobotController(config)

    def reset(self) -> None:
        self._controller.reset()

    def update(self, *, command: MotionCommand, state, dt: float) -> MotionResult:
        legacy = UserCommand(
            forward_speed_m_s=command.vx_m_s,
            yaw_rate_rad_s=command.yaw_rate_rad_s,
        )
        actuator, debug = self._controller.update(command=legacy, state=state, dt=dt)
        roll, pitch, _ = quaternion_wxyz_to_rpy(state.imu.orientation_wxyz)
        efforts = {
            ActuatorId.LEFT_HIP_PITCH: actuator.left_hip_nm,
            ActuatorId.LEFT_KNEE_PITCH: actuator.left_knee_nm,
            ActuatorId.LEFT_WHEEL: actuator.left_wheel_nm,
            ActuatorId.HIP_ROLL_COMMON: 0.0,
            ActuatorId.RIGHT_HIP_PITCH: actuator.right_hip_nm,
            ActuatorId.RIGHT_KNEE_PITCH: actuator.right_knee_nm,
            ActuatorId.RIGHT_WHEEL: actuator.right_wheel_nm,
        }
        skill = MotionSkill.DRIVE if (
            abs(command.vx_m_s) > 1e-6 or abs(command.yaw_rate_rad_s) > 1e-6
        ) else MotionSkill.STAND
        return MotionResult(
            efforts_nm=efforts,
            telemetry=MotionTelemetry(
                handler="pid",
                active_skill=skill.value,
                roll_rad=float(roll),
                pitch_rad=float(pitch),
                requested_vx_m_s=command.vx_m_s,
                measured_vx_m_s=float(debug.measured_forward_speed_m_s),
                safety_state=str(debug.controller_mode).lower(),
                details={"legacy_debug": debug},
            ),
        )
