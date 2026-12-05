"""Policy-bank motion handler with no dependency on PID control."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from steadybot.control.neural.observation import ObservationBuilder
from steadybot.control.neural.policy import PolicyRuntime
from steadybot.control.neural.safety import ActionSafetyEnvelope, SafetyConfig
from steadybot.control.neural.scheduler import BehaviorManager, SchedulerConfig
from steadybot.control.orientation import quaternion_wxyz_to_rpy
from steadybot.domain.motion import (
    MotionCommand,
    MotionResult,
    MotionSkill,
    MotionTelemetry,
    RobotMorphology,
)


@dataclass(frozen=True)
class NeuralHandlerConfig:
    control_frequency_hz: float = 50.0
    wheel_radius_m: float = 0.075
    command_timeout_s: float = 0.50


class NeuralMotionHandler:
    """Selects one preloaded policy per tick and directly commands efforts."""

    def __init__(self, *, morphology: RobotMorphology,
                 policies: dict[MotionSkill, PolicyRuntime],
                 config: NeuralHandlerConfig = NeuralHandlerConfig(),
                 scheduler_config: SchedulerConfig = SchedulerConfig(),
                 safety_config: SafetyConfig = SafetyConfig()) -> None:
        missing = set(MotionSkill)-set(policies)
        if missing:
            raise ValueError(f"missing policies: {sorted(skill.value for skill in missing)}")
        self.morphology = morphology
        self.policies = dict(policies)  # sessions are created once and retained
        self.c = config
        self.observations = ObservationBuilder(morphology, config.wheel_radius_m)
        self.scheduler = BehaviorManager(scheduler_config)
        self.safety = ActionSafetyEnvelope(morphology, safety_config)
        for skill, policy in self.policies.items():
            if policy.input_size != self.observations.size:
                raise ValueError(f"{skill.value} input {policy.input_size} != {self.observations.size}")
            if policy.output_size != morphology.action_size:
                raise ValueError(f"{skill.value} output {policy.output_size} != {morphology.action_size}")
        self.reset()

    def reset(self) -> None:
        self.observations.reset()
        self.scheduler.reset()
        self.safety.reset()
        self._until_tick_s = 0.0
        self._effort = np.zeros(self.morphology.action_size, dtype=np.float32)
        self._last_sequence = -1

    def update(self, *, command: MotionCommand, state, dt: float) -> MotionResult:
        roll, pitch, _ = quaternion_wxyz_to_rpy(state.imu.orientation_wxyz)
        speed = self.observations.encoder_speed(state)
        roll_values = [
            joint.position_rad for joint in (state.left.hip_roll, state.right.hip_roll)
            if joint is not None
        ]
        hip_roll = float(np.mean(roll_values)) if roll_values else 0.0
        if command.sequence < self._last_sequence:
            self.safety.latch_fault("stale_command_sequence")
        else:
            self._last_sequence = command.sequence
        if command.timestamp_s > 0.0 and state.time_s-command.timestamp_s > self.c.command_timeout_s:
            self.safety.latch_fault("command_timeout")

        skill = self.scheduler.update(
            request=command.behavior,
            vx=command.vx_m_s,
            vy=command.vy_m_s,
            yaw_rate=command.yaw_rate_rad_s,
            speed=speed,
            roll=float(roll),
            pitch=float(pitch),
            dt=dt,
        )
        self._until_tick_s -= max(0.0, float(dt))
        if self.safety.fault:
            self._effort = self.safety.apply(
                np.zeros(self.morphology.action_size, dtype=np.float32), dt, hip_roll
            )
        elif self._until_tick_s <= 1e-12:
            period = 1.0/max(self.c.control_frequency_hz, 1e-6)
            self._until_tick_s += period
            observation = self.observations.build(
                state=state,
                command=command,
                previous_action=self.safety.previous_normalized,
            )
            try:
                raw = self.policies[skill].infer(observation)
            except Exception as exc:  # hardware loop must fail closed
                self.safety.latch_fault(f"inference:{type(exc).__name__}")
                raw = np.zeros(self.morphology.action_size, dtype=np.float32)
            self._effort = self.safety.apply(raw, period, hip_roll)

        efforts = {
            spec.actuator_id: float(self._effort[index])
            for index, spec in enumerate(self.morphology.actuators)
            if spec.active
        }
        return MotionResult(
            efforts_nm=efforts,
            telemetry=MotionTelemetry(
                handler="neural",
                active_skill=skill.value,
                roll_rad=float(roll),
                pitch_rad=float(pitch),
                requested_vx_m_s=command.vx_m_s,
                measured_vx_m_s=speed,
                safety_state=self.safety.fault or "ok",
                details={
                    "policy_rate_hz": self.c.control_frequency_hz,
                    "schema_hash": self.morphology.schema_hash,
                },
            ),
        )
