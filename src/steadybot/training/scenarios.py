"""Named scenario registry shared by training and evaluation configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ScenarioName(str, Enum):
    STAND = "stand"
    PUSH_RECOVERY = "push_recovery"
    START = "start"
    VELOCITY_TRACKING = "velocity_tracking"
    BRAKE_TO_STAND = "brake_to_stand"
    TRAJECTORY = "trajectory"
    SINGLE_WHEEL_OBSTACLE = "single_wheel_obstacle"
    ROUGH_TERRAIN = "rough_terrain"
    SLOPE = "slope"
    RAMP = "ramp"
    EDGE_LANDING = "edge_landing"
    JUMP_DRIVE = "jump_drive"
    SELF_RIGHTING = "self_righting"


@dataclass(frozen=True)
class ScenarioSpec:
    name: ScenarioName
    required_skill: str
    duration_s: float


SCENARIOS = {
    spec.name: spec for spec in (
        ScenarioSpec(ScenarioName.STAND, "stand", 30.0),
        ScenarioSpec(ScenarioName.PUSH_RECOVERY, "stand", 10.0),
        ScenarioSpec(ScenarioName.START, "drive", 8.0),
        ScenarioSpec(ScenarioName.VELOCITY_TRACKING, "drive", 12.0),
        ScenarioSpec(ScenarioName.BRAKE_TO_STAND, "drive", 10.0),
        ScenarioSpec(ScenarioName.TRAJECTORY, "drive", 20.0),
        ScenarioSpec(ScenarioName.SINGLE_WHEEL_OBSTACLE, "drive", 10.0),
        ScenarioSpec(ScenarioName.ROUGH_TERRAIN, "drive", 15.0),
        ScenarioSpec(ScenarioName.SLOPE, "drive", 12.0),
        ScenarioSpec(ScenarioName.RAMP, "drive", 12.0),
        ScenarioSpec(ScenarioName.EDGE_LANDING, "jump_land", 8.0),
        ScenarioSpec(ScenarioName.JUMP_DRIVE, "jump_land", 10.0),
        ScenarioSpec(ScenarioName.SELF_RIGHTING, "get_up", 8.0),
    )
}


def scenario(name: str | ScenarioName) -> ScenarioSpec:
    try:
        return SCENARIOS[ScenarioName(name)]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unknown scenario {name!r}; choices: {[x.value for x in ScenarioName]}") from exc
