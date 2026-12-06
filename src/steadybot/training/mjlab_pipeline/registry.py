"""Static task registry shared by CLI, MJLab registration and manifests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PolicyFamily(str, Enum):
    STAND = "Stand"
    DRIVE = "Drive"
    JUMP_LAND = "JumpLand"
    GET_UP = "GetUp"


class TerrainVariant(str, Enum):
    FLAT = "Flat"
    ROUGH = "Rough"
    ALL = "All"


_SCENARIOS = {
    PolicyFamily.STAND: ("stand", "push_recovery"),
    PolicyFamily.DRIVE: (
        "start", "velocity_tracking", "brake_to_stand", "trajectory",
        "single_wheel_obstacle", "rough_terrain", "slope", "ramp",
    ),
    PolicyFamily.JUMP_LAND: ("edge_landing", "jump_drive"),
    PolicyFamily.GET_UP: ("self_righting",),
}


@dataclass(frozen=True)
class SteadyBotTaskDefinition:
    task_id: str
    family: PolicyFamily
    terrain: TerrainVariant
    scenarios: tuple[str, ...]
    actor_observation_size: int = 45
    action_size: int = 8
    policy_rate_hz: int = 50
    physics_rate_hz: int = 500

    @property
    def experiment_name(self) -> str:
        if self.task_id == "Mjlab-FollowPoint-Flat-SteadyBot":
            return "steadybot_follow_point_flat"
        return f"steadybot_{self.family.value.lower()}_{self.terrain.value.lower()}"


def _scenarios(family: PolicyFamily, terrain: TerrainVariant) -> tuple[str, ...]:
    all_scenarios = _SCENARIOS[family]
    if terrain is TerrainVariant.ALL:
        return (
            all_scenarios
            if "rough_terrain" in all_scenarios
            else all_scenarios + ("rough_terrain",)
        )
    if terrain is TerrainVariant.FLAT:
        return tuple(s for s in all_scenarios if s not in {
            "rough_terrain", "slope", "ramp", "single_wheel_obstacle",
        }) or all_scenarios
    rough = tuple(s for s in all_scenarios if s in {
        "rough_terrain", "slope", "ramp", "single_wheel_obstacle",
        "edge_landing", "jump_drive", "self_righting", "push_recovery",
    }) or all_scenarios
    return rough if "rough_terrain" in rough else rough + ("rough_terrain",)


STEADYBOT_TASKS = {
    task_id: SteadyBotTaskDefinition(task_id, family, terrain, _scenarios(family, terrain))
    for family in PolicyFamily
    for terrain in TerrainVariant
    for task_id in (f"Mjlab-{family.value}-{terrain.value}-SteadyBot",)
}


STEADYBOT_TASKS["Mjlab-FollowPoint-Flat-SteadyBot"] = SteadyBotTaskDefinition(
    "Mjlab-FollowPoint-Flat-SteadyBot", PolicyFamily.DRIVE, TerrainVariant.FLAT, ("follow_point",)
)


def task_definition(task_id: str) -> SteadyBotTaskDefinition:
    try:
        return STEADYBOT_TASKS[task_id]
    except KeyError as exc:
        raise ValueError(f"unknown SteadyBot MJLab task {task_id!r}") from exc


def policy_family(value: str) -> PolicyFamily:
    normalized = value.replace("_", "").replace("-", "").lower()
    for family in PolicyFamily:
        if family.value.lower() == normalized:
            return family
    raise ValueError(f"unknown policy family {value!r}")
