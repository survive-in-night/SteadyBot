"""Hardware-neutral motion contracts shared by PID and learned handlers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from types import MappingProxyType
from typing import Mapping

from steadybot.domain.model import ActuatorCommand, RuntimeRobotState


class JointId(str, Enum):
    LEFT_HIP_PITCH = "left.hip_pitch"
    LEFT_KNEE_PITCH = "left.knee_pitch"
    LEFT_WHEEL = "left.wheel"
    LEFT_HIP_ROLL = "left.hip_roll"
    RIGHT_HIP_PITCH = "right.hip_pitch"
    RIGHT_KNEE_PITCH = "right.knee_pitch"
    RIGHT_WHEEL = "right.wheel"
    RIGHT_HIP_ROLL = "right.hip_roll"


class ActuatorId(str, Enum):
    LEFT_HIP_PITCH = "left.hip_pitch"
    LEFT_KNEE_PITCH = "left.knee_pitch"
    LEFT_WHEEL = "left.wheel"
    HIP_ROLL_COMMON = "hip_roll.common"
    RIGHT_HIP_PITCH = "right.hip_pitch"
    RIGHT_KNEE_PITCH = "right.knee_pitch"
    RIGHT_WHEEL = "right.wheel"
    RESERVED = "reserved"


@dataclass(frozen=True)
class JointSpec:
    joint_id: JointId
    active: bool = True


@dataclass(frozen=True)
class ActuatorSpec:
    actuator_id: ActuatorId
    effort_limit_nm: float
    active: bool = True


@dataclass(frozen=True)
class RobotMorphology:
    """Versioned fixed policy layout with optional, masked actuator slots."""

    schema_version: int
    joints: tuple[JointSpec, ...]
    actuators: tuple[ActuatorSpec, ...]

    @property
    def action_size(self) -> int:
        return len(self.actuators)

    @property
    def active_mask(self) -> tuple[float, ...]:
        return tuple(1.0 if joint.active else 0.0 for joint in self.joints)

    @property
    def action_mask(self) -> tuple[float, ...]:
        return tuple(1.0 if actuator.active else 0.0 for actuator in self.actuators)

    @property
    def schema_hash(self) -> str:
        payload = {
            "version": self.schema_version,
            "joints": [
                (j.joint_id.value, j.active) for j in self.joints
            ],
            "actuators": [
                (a.actuator_id.value, a.effort_limit_nm, a.active)
                for a in self.actuators
            ],
        }
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()


DEFAULT_MORPHOLOGY = RobotMorphology(
    schema_version=2,
    joints=(
        JointSpec(JointId.LEFT_HIP_PITCH),
        JointSpec(JointId.LEFT_KNEE_PITCH),
        JointSpec(JointId.LEFT_WHEEL),
        JointSpec(JointId.LEFT_HIP_ROLL),
        JointSpec(JointId.RIGHT_HIP_PITCH),
        JointSpec(JointId.RIGHT_KNEE_PITCH),
        JointSpec(JointId.RIGHT_WHEEL),
        JointSpec(JointId.RIGHT_HIP_ROLL),
    ),
    actuators=(
        ActuatorSpec(ActuatorId.LEFT_HIP_PITCH, 4.0),
        ActuatorSpec(ActuatorId.LEFT_KNEE_PITCH, 4.0),
        ActuatorSpec(ActuatorId.LEFT_WHEEL, 2.2),
        ActuatorSpec(ActuatorId.HIP_ROLL_COMMON, 1.5),
        ActuatorSpec(ActuatorId.RIGHT_HIP_PITCH, 4.0),
        ActuatorSpec(ActuatorId.RIGHT_KNEE_PITCH, 4.0),
        ActuatorSpec(ActuatorId.RIGHT_WHEEL, 2.2),
        ActuatorSpec(ActuatorId.RESERVED, 0.0, active=False),
    ),
)


class BehaviorRequest(str, Enum):
    AUTO = "auto"
    STAND = "stand"
    DRIVE = "drive"
    JUMP = "jump"
    GET_UP = "get_up"
    STOP = "stop"


class MotionSkill(str, Enum):
    STAND = "stand"
    DRIVE = "drive"
    JUMP_LAND = "jump_land"
    GET_UP = "get_up"


@dataclass(frozen=True)
class MotionCommand:
    behavior: BehaviorRequest = BehaviorRequest.AUTO
    vx_m_s: float = 0.0
    vy_m_s: float = 0.0
    yaw_rate_rad_s: float = 0.0
    sequence: int = 0
    timestamp_s: float = 0.0


@dataclass(frozen=True)
class MotionTelemetry:
    handler: str
    active_skill: str
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    requested_vx_m_s: float = 0.0
    measured_vx_m_s: float = 0.0
    safety_state: str = "ok"
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


@dataclass(frozen=True)
class MotionResult:
    efforts_nm: Mapping[ActuatorId, float]
    telemetry: MotionTelemetry

    def __post_init__(self) -> None:
        object.__setattr__(self, "efforts_nm", MappingProxyType(dict(self.efforts_nm)))

    def to_legacy_actuator_command(self) -> ActuatorCommand:
        get = lambda key: float(self.efforts_nm.get(key, 0.0))
        return ActuatorCommand(
            left_hip_nm=get(ActuatorId.LEFT_HIP_PITCH),
            left_knee_nm=get(ActuatorId.LEFT_KNEE_PITCH),
            left_wheel_nm=get(ActuatorId.LEFT_WHEEL),
            right_hip_nm=get(ActuatorId.RIGHT_HIP_PITCH),
            right_knee_nm=get(ActuatorId.RIGHT_KNEE_PITCH),
            right_wheel_nm=get(ActuatorId.RIGHT_WHEEL),
            hip_roll_common_nm=get(ActuatorId.HIP_ROLL_COMMON),
        )


def legacy_state_joints(state: RuntimeRobotState):
    """Expose the current six-joint state through the extensible identifiers."""
    return {
        JointId.LEFT_HIP_PITCH: state.left.hip,
        JointId.LEFT_KNEE_PITCH: state.left.knee,
        JointId.LEFT_WHEEL: state.left.wheel,
        JointId.LEFT_HIP_ROLL: state.left.hip_roll,
        JointId.RIGHT_HIP_PITCH: state.right.hip,
        JointId.RIGHT_KNEE_PITCH: state.right.knee,
        JointId.RIGHT_WHEEL: state.right.wheel,
        JointId.RIGHT_HIP_ROLL: state.right.hip_roll,
    }
