"""Handler-independent effort validation and rate limiting."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from steadybot.domain.motion import RobotMorphology


@dataclass(frozen=True)
class SafetyConfig:
    low_pass_new_weight: float = 0.7
    effort_slew_nm_s: float = 20.0
    hip_roll_soft_limit_rad: float = np.deg2rad(8.0)
    hip_roll_hard_limit_rad: float = np.deg2rad(10.0)


class ActionSafetyEnvelope:
    def __init__(self, morphology: RobotMorphology, config: SafetyConfig = SafetyConfig()):
        self.morphology = morphology
        self.c = config
        self.reset()

    def reset(self) -> None:
        self.previous_normalized = np.zeros(self.morphology.action_size, dtype=np.float32)
        self.previous_effort = np.zeros(self.morphology.action_size, dtype=np.float32)
        self.fault = ""

    def latch_fault(self, reason: str) -> None:
        if not self.fault:
            self.fault = str(reason)

    def apply(self, raw_action, dt: float, hip_roll_rad: float | None = None) -> np.ndarray:
        action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if action.size != self.morphology.action_size or not np.all(np.isfinite(action)):
            self.latch_fault("invalid_policy_output")
        if self.fault:
            action = np.zeros(self.morphology.action_size, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        alpha = float(np.clip(self.c.low_pass_new_weight, 0.0, 1.0))
        filtered = alpha*action+(1.0-alpha)*self.previous_normalized
        limits = np.asarray([
            spec.effort_limit_nm if spec.active else 0.0
            for spec in self.morphology.actuators
        ], dtype=np.float32)
        desired = filtered*limits
        if hip_roll_rad is not None and np.isfinite(hip_roll_rad):
            soft = self.c.hip_roll_soft_limit_rad
            hard = self.c.hip_roll_hard_limit_rad
            if abs(hip_roll_rad) > soft and np.sign(desired[3]) == np.sign(hip_roll_rad):
                scale = np.clip((hard - abs(hip_roll_rad)) / max(hard - soft, 1e-9), 0.0, 1.0)
                desired[3] *= scale
        delta = max(0.0, self.c.effort_slew_nm_s*float(dt))
        effort = np.clip(desired, self.previous_effort-delta, self.previous_effort+delta)
        effort = np.clip(effort, -limits, limits)
        self.previous_normalized = np.divide(
            effort, limits, out=np.zeros_like(effort), where=limits > 0.0
        )
        self.previous_effort = effort
        return effort.copy()
