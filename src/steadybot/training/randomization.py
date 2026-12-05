"""Validated sim-to-real randomization ranges."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class RandomizationRange:
    nominal: float
    minimum: float
    maximum: float
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.minimum > self.nominal or self.nominal > self.maximum:
            raise ValueError("randomization range must satisfy min <= nominal <= max")

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.minimum, self.maximum) if self.enabled else self.nominal


REQUIRED_RANDOMIZATIONS = frozenset({
    "sensor_noise", "sensor_bias", "sensor_latency_s", "control_latency_s",
    "actuator_strength", "actuator_time_constant_s", "actuator_dead_zone",
    "battery_scale", "base_mass", "com_x", "com_y", "com_z",
    "joint_zero_offset", "joint_damping", "wheel_radius", "track_width",
    "ground_friction", "wheel_friction", "restitution", "external_impulse",
})


def validate_randomizations(raw: dict[str, dict]) -> dict[str, RandomizationRange]:
    missing = REQUIRED_RANDOMIZATIONS-set(raw)
    if missing:
        raise ValueError(f"missing randomization ranges: {sorted(missing)}")
    return {name: RandomizationRange(**values) for name, values in raw.items()}
