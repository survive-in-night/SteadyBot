"""Strict training preset loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from steadybot.training.adaptive_envs import AdaptiveEnvironmentConfig, MemoryCalibration
from steadybot.training.randomization import validate_randomizations
from steadybot.training.rewards import RewardWeights, validate_reward_mapping
from steadybot.training.scenarios import scenario


@dataclass(frozen=True)
class PpoConfig:
    learning_rate: float = 3e-4
    rollout_steps: int = 32
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_updates: int = 10000
    checkpoint_every: int = 100


@dataclass(frozen=True)
class TrainingPhysicsConfig:
    episode_seconds: float = 8.0
    action_repeat: int = 10
    solver_iterations: int = 3
    linesearch_iterations: int = 4


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    skill: str
    scenarios: tuple[str, ...]
    scenario_weights: dict[str, float]
    adaptive: AdaptiveEnvironmentConfig
    memory_calibration: MemoryCalibration
    ppo: PpoConfig
    physics: TrainingPhysicsConfig
    rewards: RewardWeights
    randomization: dict
    output_dir: Path


def _read_raw(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    if path in seen:
        raise ValueError(f"cyclic training config inheritance at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    merged = _read_raw((path.parent/parent).resolve(), seen | {path})
    merged.update(raw)
    return merged


def load_training_config(path: str | Path, *, skill_override: str | None = None) -> TrainingConfig:
    path = Path(path).resolve()
    raw = _read_raw(path)
    skill = skill_override or str(raw["skill"])
    if skill not in {"stand", "drive", "jump_land", "get_up"}:
        raise ValueError(f"unknown skill {skill!r}")
    scenario_names = tuple(str(item) for item in raw["scenarios"])
    for name in scenario_names:
        spec = scenario(name)
        if spec.required_skill != skill:
            raise ValueError(f"scenario {name} belongs to {spec.required_skill}, not {skill}")
    scenario_weights = {
        name: float(raw.get("scenario_weights", {}).get(name, 1.0))
        for name in scenario_names
    }
    if any(value <= 0 for value in scenario_weights.values()):
        raise ValueError("scenario weights must be positive")
    unknown_weights = set(raw.get("scenario_weights", {}))-set(scenario_names)
    if unknown_weights:
        raise ValueError(f"weights provided for inactive scenarios: {sorted(unknown_weights)}")
    return TrainingConfig(
        seed=int(raw.get("seed", 0)),
        skill=skill,
        scenarios=scenario_names,
        scenario_weights=scenario_weights,
        adaptive=AdaptiveEnvironmentConfig(**raw["adaptive"]),
        memory_calibration=MemoryCalibration(**raw["memory_calibration"]),
        ppo=PpoConfig(**raw["ppo"]),
        physics=TrainingPhysicsConfig(**raw["physics"]),
        rewards=validate_reward_mapping(raw["rewards"]),
        randomization=validate_randomizations(raw["randomization"]),
        output_dir=(path.parent/raw.get("output_dir", "../artifacts/training")).resolve(),
    )
