"""Named, configurable reward components usable with NumPy or JAX arrays."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class RewardWeights:
    upright: float = 6.0
    angular_rate: float = 0.25
    velocity_tracking: float = 2.0
    yaw_tracking: float = 1.0
    action_rate: float = 0.02
    effort: float = 0.005
    joint_limit: float = 2.0
    survival: float = 0.5
    transition: float = 2.0
    landing_impact: float = 0.05


def validate_reward_mapping(raw: dict[str, float]) -> RewardWeights:
    known = {item.name for item in fields(RewardWeights)}
    unknown = set(raw)-known
    if unknown:
        raise ValueError(f"unknown reward components: {sorted(unknown)}")
    return RewardWeights(**{key: float(value) for key, value in raw.items()})


def weighted_reward(components: dict[str, object], weights: RewardWeights):
    """Sum named terms; values may be scalars, NumPy arrays, or JAX arrays."""
    total = 0.0
    for name, value in components.items():
        if not hasattr(weights, name):
            raise ValueError(f"reward component {name!r} has no configured weight")
        total = total+getattr(weights, name)*value
    return total
