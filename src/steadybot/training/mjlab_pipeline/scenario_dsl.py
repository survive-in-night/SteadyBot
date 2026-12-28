"""Validated, data-only scene and scenario programs for SteadyBot training.

The DSL deliberately contains no import names or executable expressions.  A
document may only select operators from the catalog below.  Compilation turns
all geometry into a fixed topology before a Warp environment is created.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco


SCHEMA_VERSION = 1
PRIMITIVES = frozenset({"box", "cylinder", "capsule", "ramp", "platform", "rough_grid"})
CONDITION_OPERATORS = frozenset({
    "timer", "contact", "upright", "fallen", "height", "speed",
    "support_height", "attitude", "landing", "jump_progress", "counter",
    "zone", "position", "distance_traveled", "airborne", "course_complete",
    "all", "any", "not",
})
REWARD_OPERATORS = frozenset({
    "camera_horizon", "angular_stability", "body_height",
    "support_height", "stationary_support", "collapse", "joint_limit",
    "velocity_tracking", "yaw_tracking", "yaw_rate_error_l2", "action_rate", "torque",
    "vertical_stability", "planar_drift", "leg_symmetry", "custom_counters",
    "attitude_l2", "angular_motion_l2", "vertical_motion_l2",
    "planar_motion_l2", "leg_asymmetry_l2", "linear_acceleration_l2",
    "linear_jerk_l2", "unintended_airborne",
    "landing_settling", "jump_progress", "upright_completion",
    "failure_termination", "standing_time", "follow_distance", "follow_distance_quartic", "follow_velocity", "stand_position_error", "level_chassis",
})
EVENT_OPERATORS = frozenset({"none", "push", "impulse", "command"})
MOTION_OPERATORS = frozenset({"oscillate", "linear", "waypoints", "rotate"})
MOTION_LOOPS = frozenset({"once", "loop", "ping_pong"})
COUNTER_MODES = frozenset({"per_step", "rising_edge", "falling_edge", "once"})
COUNTER_AGGREGATIONS = frozenset({"sum", "count", "last", "min", "max"})
COUNTER_RESETS = frozenset({"episode", "phase", "never"})


class ScenarioValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ScenarioProgram:
    source: Path
    document: dict[str, Any]
    digest: str

    @property
    def scenario_names(self) -> tuple[str, ...]:
        return tuple(item["id"] for item in self.document["scenarios"])

    @property
    def action_operators(self) -> tuple[str, ...]:
        return tuple(sorted({
            event.get("operator", "none")
            for scenario in self.document["scenarios"]
            for phase in scenario["phases"]
            for event in phase.get("events", [])
        }))

    def to_runtime_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.document))

    def select(self, scenario_names: tuple[str, ...]) -> "ScenarioProgram":
        """Return a deterministically hashed variant containing selected scenarios."""
        wanted = set(scenario_names)
        document = self.to_runtime_dict()
        document["scenarios"] = [
            scenario for scenario in document["scenarios"] if scenario["id"] in wanted
        ]
        missing = wanted - {item["id"] for item in document["scenarios"]}
        if missing:
            raise ScenarioValidationError(f"scenario program does not define {sorted(missing)}")
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
        return ScenarioProgram(
            self.source,
            document,
            hashlib.sha256(canonical.encode()).hexdigest(),
        )


def _object(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ScenarioValidationError(f"{context} must be an object")
    return value


def _array(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ScenarioValidationError(f"{context} must be an array")
    return value


def _keys(value: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ScenarioValidationError(f"unknown {context} keys: {sorted(unknown)}")


def _distribution(value: Any, context: str) -> None:
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ScenarioValidationError(f"{context} must be finite")
        return
    if isinstance(value, list) and len(value) in (2, 3):
        if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in value):
            raise ScenarioValidationError(f"{context} distribution must be finite")
        return
    item = _object(value, context)
    _keys(item, {"nominal", "min", "max", "enabled"}, context)
    for key in ("nominal", "min", "max"):
        if key not in item or not isinstance(item[key], (int, float)):
            raise ScenarioValidationError(f"{context}.{key} is required")
    if float(item["min"]) > float(item["nominal"]) or float(item["nominal"]) > float(item["max"]):
        raise ScenarioValidationError(f"{context} requires min <= nominal <= max")


def _vector(value: Any, length: int, context: str) -> None:
    items = _array(value, context)
    if len(items) != length:
        raise ScenarioValidationError(f"{context} must contain {length} values")
    for index, item in enumerate(items):
        _distribution(item, f"{context}[{index}]")


def _condition(item: Any, context: str) -> None:
    item = _object(item, context)
    _keys(
        item,
        {
            "operator", "value", "min", "max", "conditions", "counter",
            "robot_parts", "objects", "center", "size", "radius", "easy_center",
        },
        context,
    )
    operator = item.get("operator")
    if operator not in CONDITION_OPERATORS:
        raise ScenarioValidationError(f"unknown condition operator {operator!r}")
    if operator in {"all", "any"}:
        children = _array(item.get("conditions"), f"{context}.conditions")
        if not children:
            raise ScenarioValidationError(f"{context}.conditions cannot be empty")
        for index, child in enumerate(children):
            _condition(child, f"{context}.conditions[{index}]")
    if operator == "not":
        children = _array(item.get("conditions"), f"{context}.conditions")
        if len(children) != 1:
            raise ScenarioValidationError(f"{context}.conditions must contain one condition")
        _condition(children[0], f"{context}.conditions[0]")
    for key in ("robot_parts", "objects"):
        if key in item:
            names = _array(item[key], f"{context}.{key}")
            if not names or not all(isinstance(name, str) and name for name in names):
                raise ScenarioValidationError(f"{context}.{key} must contain names")
    if operator == "counter" and not isinstance(item.get("counter"), str):
        raise ScenarioValidationError(f"{context}.counter is required")
    if operator in {"zone", "position"}:
        if "objects" not in item and "center" not in item:
            raise ScenarioValidationError(f"{context} requires objects or center")
        if "center" in item:
            _vector(item["center"], 3, f"{context}.center")
        if "easy_center" in item:
            _vector(item["easy_center"], 3, f"{context}.easy_center")
        if "size" in item:
            _vector(item["size"], 3, f"{context}.size")
        if "radius" in item:
            _distribution(item["radius"], f"{context}.radius")


def _motion(item: Any, context: str) -> None:
    item = _object(item, context)
    _keys(item, {
        "operator", "axis", "amplitude", "period_s", "phase_deg", "speed",
        "points", "loop", "start_delay_s", "activation", "angular_speed_deg_s",
    }, context)
    operator = item.get("operator")
    if operator not in MOTION_OPERATORS:
        raise ScenarioValidationError(f"unknown motion operator {operator!r}")
    _vector(item.get("axis", [1, 0, 0]), 3, f"{context}.axis")
    _distribution(item.get("start_delay_s", 0.0), f"{context}.start_delay_s")
    if distribution_bounds(item.get("start_delay_s", 0.0))[0] < 0:
        raise ScenarioValidationError(f"{context}.start_delay_s cannot be negative")
    if "activation" in item:
        _condition(item["activation"], f"{context}.activation")
    if operator == "oscillate":
        _distribution(item.get("amplitude", 0.0), f"{context}.amplitude")
        _distribution(item.get("period_s", 1.0), f"{context}.period_s")
        _distribution(item.get("phase_deg", 0.0), f"{context}.phase_deg")
        if distribution_bounds(item.get("period_s", 1.0))[0] <= 0:
            raise ScenarioValidationError(f"{context}.period_s must be positive")
    elif operator in {"linear", "waypoints"}:
        _distribution(item.get("speed", 0.1), f"{context}.speed")
        if distribution_bounds(item.get("speed", 0.1))[0] <= 0:
            raise ScenarioValidationError(f"{context}.speed must be positive")
    elif operator == "rotate":
        _distribution(item.get("angular_speed_deg_s", 30.0), f"{context}.angular_speed_deg_s")
    if operator == "waypoints":
        points = _array(item.get("points"), f"{context}.points")
        if len(points) < 2:
            raise ScenarioValidationError(f"{context}.points requires at least two waypoints")
        for index, point in enumerate(points):
            _vector(point, 3, f"{context}.points[{index}]")
        if item.get("loop", "ping_pong") not in MOTION_LOOPS:
            raise ScenarioValidationError(f"invalid waypoint loop in {context}")


def _condition_object_references(item: dict[str, Any]) -> set[str]:
    result = set(item.get("objects", ()))
    for child in item.get("conditions", ()):
        result.update(_condition_object_references(child))
    return result


def _load_inherited(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ScenarioValidationError(f"scenario inheritance cycle at {path}")
    seen.add(path)
    raw = _object(json.loads(path.read_text(encoding="utf-8")), str(path))
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    base = _load_inherited(path.parent / str(parent), seen)
    # Scenario arrays replace as an atomic program; mappings merge recursively.
    def merge(left, right):
        result = dict(left)
        for key, value in right.items():
            result[key] = merge(result[key], value) if (
                isinstance(value, dict) and isinstance(result.get(key), dict)
            ) else value
        return result
    return merge(base, raw)


def load_scenario_program(path: Path) -> ScenarioProgram:
    path = path.resolve()
    document = _load_inherited(path, set())
    from .hardware import BASE, LEGS, LIMITS, ROBOT, ROOT
    if path.is_relative_to(ROOT / "modes") and "jump" in document:
        j = document["jump"]
        j.update(link_m=LEGS["link_m"], heights_m=LEGS["heights_m"].copy(),
                 leg_speed_rad_s=LIMITS["leg_rad_s"])
        if "universal" in j:
            u = j["universal"]
            drive = "wheel_torque" if u.get("wheel", {}).get("mode") == "torque" else "wheel_velocity"
            u.update(base_mass_kg=BASE["mass_kg"], knee_max_deg=LEGS["knee_max_deg"],
                     wheel=ROBOT[drive].copy())
    _keys(document, {"schema_version", "id", "family", "scenarios", "curriculum", "randomization", "collapse_dwell_s", "pursuit_limits", "pursuit_recovery", "observe_target_bearing", "group_weights", "ppo_objectives", "ppo_passes", "leg_posture", "vary_early_routes", "target_spawn_radius_m", "stationary_target", "full_speed_distance_m", "adaptive_reach_rewards", "far_speed_reward_boost", "terrain_seed", "jump"}, "document")
    if "jump" in document or document.get("id") == "jump-mit-v1":
        j = document.get("jump")
        if (document.get("id") not in ("jump-mit-v1","universal-c-128") or not isinstance(j, dict)
                or type(j.get("z_interval_s",20)) not in (int,float)
                or not 1 <= j.get("z_interval_s",20) <= 3600
                or set(j) - {"universal", "link_m", "z_interval_s", "weights", "stand_tilt_deg", "mix", "leg_speed_rad_s", "push_kd", "push_speed_m_s", "preload_ramp_s", "preload_min_s", "preload_lookahead_s", "thrust_timeout_s", "push_knee_fraction", "residual", "posture_assist", "imitation", "common_preload_z", "min_push_gain"} != {"heights_m", "peak_m", "settle_s"}
                or j.get("link_m", .1) not in (.1, .12, .14, LEGS["link_m"])
                or type(j["settle_s"]) not in (int, float) or not .3 <= j["settle_s"] <= 2
                or any(not isinstance(j[k], list) or len(j[k]) != n
                       or not all(type(v) in (float, int) and 0 < v <= .25 for v in j[k])
                       or sorted(set(j[k])) != j[k] for k, n in (("heights_m",3),("peak_m",2)))):
            raise ScenarioValidationError("Invalid Jump MIT parameters")
        for name, upper in (("preload_ramp_s", .4), ("preload_min_s", .4),
                            ("preload_lookahead_s", .1), ("thrust_timeout_s", .55),
                            ("push_knee_fraction", 1.)):
            if name in j and (type(j[name]) not in (int, float) or not 0 < j[name] <= upper):
                raise ScenarioValidationError(f"Invalid jump setting {name}")
        drive_keys = ("leg_speed_rad_s", "push_kd", "push_speed_m_s")
        if any(k in j for k in drive_keys) and not all(
            type(j.get(k)) in (int, float) and math.isfinite(j[k]) and j[k] > 0
            for k in drive_keys
        ):
            raise ScenarioValidationError("Invalid Jump MIT push parameters")
        if "stand_tilt_deg" in j:
            limits = j["stand_tilt_deg"]
            if (not isinstance(limits, list) or len(limits) != 2
                    or any(type(v) not in (int,float) for v in limits)
                    or not 0 <= limits[0] < limits[1] <= 45):
                raise ScenarioValidationError("Invalid Jump MIT stand_tilt_deg")
        from .jump_skills import WEIGHTS
        weights = j.get("weights", {})
        if not isinstance(weights, dict) or set(weights)-WEIGHTS.keys() or any(
                type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in weights.values()):
            raise ScenarioValidationError("Invalid Jump MIT weights")
        if "common_preload_z" in j or "min_push_gain" in j:
            if (not j.get("residual") or type(j.get("common_preload_z")) not in (int,float)
                    or not .5 < j["common_preload_z"] <= 1
                    or type(j.get("min_push_gain")) not in (int,float)
                    or not 0 < j["min_push_gain"] < 1):
                raise ScenarioValidationError("Invalid Jump preload or thrust gain")
        if ("universal" in j)!=(document["id"]=="universal-c-128"):
            raise ScenarioValidationError("Universal profile requires universal-c-128")
        if "universal" in j:
            u=j["universal"]
            if isinstance(u, dict) and "drive_shaping" in u:
                shaping = u["drive_shaping"]
                if isinstance(shaping, dict) and "braking" in shaping:
                    braking = shaping["braking"]
                    if (not isinstance(braking, dict)
                            or set(braking) - {"persistent_orbit"} != {"entry_speed", "overspeed", "orbit", "spin"}
                            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                   for v in braking.values())):
                        raise ScenarioValidationError("Invalid ReachPoint braking settings")
                    shaping = {k: v for k, v in shaping.items() if k != "braking"}
                if ("terrain_drive" not in u or not isinstance(shaping, dict)
                        or set(shaping) != {"linear_share", "uphill_relief", "balance_decay",
                                            "final_approach", "hold_progress"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in shaping.values())
                        or shaping["linear_share"] > 1 or shaping["uphill_relief"] >= 1
                        or shaping["balance_decay"] > 1):
                    raise ScenarioValidationError("Invalid drive shaping")
            if isinstance(u, dict) and "terrain_drive" in u:
                drive = u["terrain_drive"]
                keys = {"uphill_speed", "full_grade", "relief_m", "min_height_weight",
                        "slip_m_s", "slip_s", "stall_s", "climb", "slip", "stuck"}
                if (u.get("focus") not in ("jump_mix", "reach_terrain") or not u.get("slope_alignment")
                        or not isinstance(drive, dict) or set(drive) not in (keys, keys | {"rollback", "rollback_s"}, keys | {"rollback", "rollback_s", "gravity_match"},
                            keys | {"rollback", "rollback_s", "gravity_match", "dual_support"})
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                               for v in drive.values())
                        or drive["min_height_weight"] > 1
                        or drive["uphill_speed"] < weights.get("speed_match", WEIGHTS["speed_match"])):
                    raise ScenarioValidationError("Invalid terrain driving rewards")
            if not isinstance(u,dict) or not isinstance(u.get("wheel"),dict) or not isinstance(u.get("sensors"),dict):
                raise ScenarioValidationError("Missing Universal C instruments or wheel controller")
            if u.get("geometry", "legacy") not in ("legacy", "offset_v2", "planar_v3", "planar_v4"):
                raise ScenarioValidationError("Unknown Universal C geometry")
            if u.get("knee_max_deg", 26) not in (26, 100, LEGS["knee_max_deg"]):
                raise ScenarioValidationError("Expected legacy or full knee extension")
            if "focus" in u and u["focus"] not in ("jump_follow", "reach_flat", "reach_terrain", "jump_mix"):
                raise ScenarioValidationError("Unknown Universal C focus")
            if "second_difference" in u:
                weights2 = u["second_difference"]
                if (not isinstance(weights2, list) or len(weights2) != 4
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights2)):
                    raise ScenarioValidationError("Expected hip/knee/wheel/roll second difference weights")
            floor = u.get("drive_balance_floor", 0)
            if type(floor) not in (int, float) or not 0 <= floor <= 1:
                raise ScenarioValidationError("Invalid moving balance floor")
            if "map_spawn" in u:
                options = u["map_spawn"]
                if (u.get("focus") not in ("reach_terrain", "jump_mix")
                        or not isinstance(options, dict) or set(options) not in ({"uphill_fraction"}, {"uphill_fraction", "stand_updates"}, {"uphill_fraction", "stand_updates", "flat_until"})
                        or type(options.get("stand_updates", 0)) is not int
                        or type(options.get("flat_until", 0)) is not int
                        or ("flat_until" in options and not options["stand_updates"] < options["flat_until"] < u["lr_steps"])
                        or not 0 <= options.get("stand_updates", 0) < u["lr_steps"]
                        or type(options["uphill_fraction"]) not in (int, float)
                        or not 0 <= options["uphill_fraction"] <= 1
                        or (u["focus"] == "jump_mix" and options["uphill_fraction"] and not u.get("reserve_jump_worlds"))):
                    raise ScenarioValidationError("Invalid whole-map spawn settings")
            for key in ("hold", "hold_quality", "hold_reset", "hold_reset_per_s"):
                value = u.get(key, 0)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ScenarioValidationError(f"Invalid ReachPoint reward {key}")
            if u.get("body_height_reward", "all") not in ("all", "posture", "off"):
                raise ScenarioValidationError("Invalid body height reward mode")
            if "tilt_credit" in u:
                curve = u["tilt_credit"]
                if ("moving_recovery" not in u or not isinstance(curve, list) or len(curve) < 2
                        or any(not isinstance(point, list) or len(point) != 2 or
                               any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                               for point in curve)
                        or not 0 <= curve[0][0] < curve[-1][0] < 90
                        or curve[0][1] != 1 or curve[-1][1] != 0
                        or any(a >= b or x <= y for (a, x), (b, y) in zip(curve, curve[1:]))):
                    raise ScenarioValidationError("Expected increasing tilt angles and decreasing credit from 1 to 0")
            if "moving_recovery" in u:
                settings = u["moving_recovery"]
                base_keys = {"weight", "push_probability", "push_torque_nm", "push_duration_s"}
                if (not isinstance(settings, dict) or set(settings) not in (
                        base_keys, base_keys | {"center_weight", "growth_cost", "accel_scale"})
                        or not {"forward_pitch", "recovery"} <= u.keys()
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in settings.values())
                        or settings.get("accel_scale", 1) <= 0 or settings["push_probability"] > 1 or not 0 < settings["push_duration_s"] <= 1):
                    raise ScenarioValidationError("Invalid moving recovery settings")
            if "forward_pitch" in u:
                pitch = u["forward_pitch"]
                if (not isinstance(pitch, dict)
                        or set(pitch) != {"start_deg", "limit_deg", "lookahead_s", "max_cost"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in pitch.values())
                        or not pitch["start_deg"] < pitch["limit_deg"] < 90
                        or pitch["lookahead_s"] > 1):
                    raise ScenarioValidationError("Invalid forward pitch penalty")
            if "uphill_balance" in u:
                balance = u["uphill_balance"]
                if (not {"tilt_credit", "forward_pitch", "terrain_drive"} <= u.keys()
                        or not isinstance(balance, dict)
                        or set(balance) != {"weight", "penalty", "width_m", "lead_m", "progress_m_s"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                               for v in balance.values())
                        or balance["lead_m"] >= balance["width_m"]
                        or not 0 < u["forward_pitch"]["start_deg"] < min(
                            u["tilt_credit"][-1][0], u["forward_pitch"]["limit_deg"]) - 5):
                    raise ScenarioValidationError("Invalid uphill balance settings")
            if "slope_alignment" in u:
                slope = u["slope_alignment"]
                if (not isinstance(slope, dict)
                        or set(slope) != {"probe_m", "deadband_deg", "full_slope_deg", "weight", "cap"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in slope.values())
                        or not 0 < slope["probe_m"] <= 1
                        or not 0 < slope["full_slope_deg"] < 90
                        or slope["deadband_deg"] >= 90):
                    raise ScenarioValidationError("Invalid slope alignment settings")
            if "mountain_reach_radius_m" in u:
                radius = u["mountain_reach_radius_m"]
                if u.get("focus") != "jump_mix" or type(radius) not in (int, float) or not 0 < radius < 1.5:
                    raise ScenarioValidationError("Invalid mixed mountain ReachPoint radius")
            if "reach_hold" in u:
                limits = u["reach_hold"]
                if (u.get("focus") not in ("reach_flat", "reach_terrain", "jump_mix") or not isinstance(limits, dict)
                        or set(limits) - {"grace_s"} != {"max_xy_speed_m_s", "max_yaw_rate_rad_s"}
                        or ("grace_s" in limits and (type(limits["grace_s"]) not in (int, float)
                                                   or not 0 <= limits["grace_s"] <= .5))
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                               for k, v in limits.items() if k != "grace_s")):
                    raise ScenarioValidationError("Invalid ReachPoint hold thresholds")
            if "climb_assist" in u:
                settings = u["climb_assist"]
                if ("leg_assist" not in u or not isinstance(settings, dict)
                        or set(settings) != {"filter_s", "prepare_s", "hip_deg", "shorten_m",
                                              "pitch_deg", "load_rad_s"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                               for v in settings.values())
                        or settings["hip_deg"] > 10 or settings["shorten_m"] > .02
                        or settings["pitch_deg"] > 8):
                    raise ScenarioValidationError("Invalid climb assistance")
            if u.get("reserve_get_up_worlds") and (
                u.get("focus") != "jump_mix" or not u.get("reserve_jump_worlds")
                or not isinstance(u.get("get_up"), dict)
                or not 0 < u["get_up"].get("jump_fraction", 0) < 1
            ):
                raise ScenarioValidationError("Reserved Get Up worlds require Jump Mix and a valid jump fraction")
            if isinstance(u.get("get_up"), dict) and "world_fraction" in u["get_up"]:
                share = u["get_up"]["world_fraction"]
                if not u.get("reserve_get_up_worlds") or type(share) not in (int, float) or not 0 < share < 1:
                    raise ScenarioValidationError("Get Up world_fraction requires a valid reserved share")
            if "get_up" in u and "hip_limit_deg" in u["get_up"]:
                if "phases" in u["get_up"]:
                    from .get_up import PHASES
                    phases = u["get_up"]["phases"]
                    if (not isinstance(phases, dict) or set(phases) != set(PHASES)
                            or any(not isinstance(row, list) or len(row) != 2
                                   or any(type(x) not in (int, float) for x in row)
                                   or not 0 <= row[0] <= 1 or not 0 <= row[1] < float("inf")
                                   for row in phases.values())):
                        raise ScenarioValidationError("Invalid Get Up phase assistance or loss weights")
                weight = u["get_up"].get("hip_direction_loss", 0)
                if type(weight) not in (int, float) or not 0 <= weight < float("inf"):
                    raise ScenarioValidationError("Get Up hip_direction_loss must be finite and nonnegative")
                limit = u["get_up"]["hip_limit_deg"]
                if u.get("focus") != "jump_mix" or type(limit) not in (int, float) or not 30 <= limit <= 135:
                    raise ScenarioValidationError("Get Up hip travel must be between 30 and 135 degrees")
            if "jump_wheel_gains" in u:
                gains = u["jump_wheel_gains"]
                if (u.get("focus") != "jump_mix" or u["wheel"].get("mode") != "torque"
                        or "leg_assist" not in u or not isinstance(gains, dict)
                        or set(gains) != {"balance", "preload", "thrust", "flight", "touch", "recover"}
                        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in gains.values())):
                    raise ScenarioValidationError("Invalid Jump Mix wheel stabilization gains")
            if "leg_assist" in u:
                legs = u["leg_assist"]
                if ("wheel_assist" not in u or not isinstance(legs, dict)
                        or set(legs) != {"hip", "knee", "roll"}):
                    raise ScenarioValidationError("Leg assistance requires three groups and wheel guidance")
                for group in legs.values():
                    if (not isinstance(group, dict)
                            or not all(type(group.get(k)) is int for k in ("start", "full", "fade", "off"))
                            or not 0 <= group["start"] < group["full"] <= group["fade"] < group["off"]
                            or not all(type(group.get(k)) in (int, float) and math.isfinite(group[k])
                                       and group[k] > 0 for k in ("peak", "loss"))
                            or group["peak"] > 1):
                        raise ScenarioValidationError("Invalid ReachPoint leg assistance")
            if "wheel_assist" in u:
                a = u["wheel_assist"]
                times = ("start", "full", "fade", "off")
                gains = ("peak", "turn", "drive", "brake", "brake_xy")
                params = ("loss", "turn_rad", "speed_m_s", "yaw_gain", "yaw_rad_s")
                if (u.get("focus") not in ("reach_terrain", "jump_mix") or not isinstance(a, dict)
                        or not all(type(a.get(k)) is int for k in times)
                        or not 0 <= a["start"] < a["full"] <= a["fade"] < a["off"]
                        or not all(type(a.get(k)) in (int, float) and math.isfinite(a[k])
                                   and a[k] > 0 for k in gains + params)
                        or any(a[k] > 1 for k in gains)):
                    raise ScenarioValidationError("Invalid ReachPoint wheel assistance")
                if "boost" in a:
                    boost = a["boost"]
                    if (not isinstance(boost, dict) or type(boost.get("full")) is not int
                            or not a["start"] < boost["full"] <= a["fade"]
                            or not all(type(boost.get(k)) in (int, float)
                                       and math.isfinite(boost[k]) and boost[k] > 0
                                       for k in ("forward", "steering", "max_added_rad_s",
                                                 "tilt_rad", "rate_rad_s"))
                            or max(boost["forward"], boost["steering"]) > 1):
                        raise ScenarioValidationError("Invalid wheel boost")
            if "reach_course" in u:
                course = u["reach_course"]
                def finite(v):
                    return type(v) in (float, int) and math.isfinite(v)
                if (u.get("focus") not in ("reach_flat", "reach_terrain") or not isinstance(course, dict)
                        or not isinstance(course.get("levels"), list) or not course["levels"]
                        or type(course.get("min_level", 1)) is not int
                        or type(course.get("front_only_updates", 0)) is not int
                        or course.get("front_only_updates", 0) < 0
                        or not 1 <= course.get("min_level", 1) <= len(course["levels"])
                        or any(not isinstance(row, list) or len(row) != 3
                               or not all(map(finite, row))
                               or not (j["mix"]["radius_m"] < row[0] < row[1] <= 15
                                       and 0 < row[2] <= 270) for row in course["levels"])
                        or any(type(course.get(k)) is not int or course[k] < 1
                               for k in ("min_trials", "windows"))
                        or not finite(course.get("success_rate"))
                        or not 0 < course["success_rate"] <= 1
                        or not finite(course.get("turn_per_rad")) or course["turn_per_rad"] < 0):
                    raise ScenarioValidationError("Invalid ReachPoint course")
            turn = u.get("reach_turn", u.get("reach_course", {}))
            if "reach_turn" in u or "away_per_rad" in turn:
                if (not isinstance(turn, dict) or
                        ("reach_turn" in u and ("reach_course" in u or u.get("focus") != "jump_mix")) or
                        any(type(turn.get(k)) not in (int, float) or not math.isfinite(turn[k])
                            or turn[k] < 0 for k in ("turn_per_rad", "away_per_rad"))):
                    raise ScenarioValidationError("Invalid ReachPoint steering rewards")
            if "recovery" in u:
                r = u["recovery"]
                keys = {"cutoff_deg", "lookahead_s", "deadband", "span", "angle",
                        "rate", "wheel_share", "drift_relief"}
                if (not isinstance(r, dict) or set(r) != keys
                        or any(type(v) not in (int, float) or not math.isfinite(v)
                               or v < 0 for v in r.values())
                        or not j.get("stand_tilt_deg") or not j.get("mix")
                        or not j["stand_tilt_deg"][1] < r["cutoff_deg"] <= 45
                        or r["span"] <= 0 or max(r["wheel_share"], r["drift_relief"]) > 1):
                    raise ScenarioValidationError("Invalid balance recovery settings")
            sensors=u["sensors"]
            ki = u["wheel"].get("ki", 0.)
            if type(ki) not in (int, float) or not math.isfinite(ki) or ki < 0:
                raise ScenarioValidationError("Invalid wheel integral gain")
            for name in ("response_time_s", "max_slew_nm_s"):
                value = u["wheel"].get(name, 1.)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ScenarioValidationError("Invalid wheel response or slew")
            mode = u["wheel"].get("mode", "velocity")
            if mode not in ("velocity", "torque") or (mode == "torque" and
                    any(k in u["wheel"] for k in ("kd", "ki", "limit_rad_s"))):
                raise ScenarioValidationError("Invalid wheel command mode or mixed units")
            for name in (() if mode == "torque" else ("limit_rad_s","kd")):
                value=u["wheel"].get(name)
                if type(value) not in (int,float) or not 0<value<=85:
                    raise ScenarioValidationError("Invalid wheel velocity controller")
            for key,minimum in (("delay_steps",0),("radar_period",1)):
                if type(sensors.get(key)) is not int or not minimum<=sensors[key]<=50:
                    raise ScenarioValidationError("Invalid instrument timing")
            if not (j.get("imitation") and j.get("leg_speed_rad_s") in (50, LIMITS["leg_rad_s"]) and j.get("posture_assist")):
                raise ScenarioValidationError("Universal requires the timed 50 rad/s MIT curriculum")
        if "imitation" in j:
            im = j["imitation"]
            if (not j.get("posture_assist") or not isinstance(im,dict)
                    or set(im)!={"angles","height","movement","warmup","off_after","solo"}
                    or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in im.values())
                    or im["solo"]>1 or type(im["warmup"]) is not int or type(im["off_after"]) is not int
                    or im["warmup"]>=im["off_after"]):
                raise ScenarioValidationError("Invalid Jump imitation weights or assistance schedule")
        if "posture_assist" in j and (type(j["posture_assist"]) is not bool or
                (j["posture_assist"] and not (j.get("residual") and j.get("z_interval_s")))):
            raise ScenarioValidationError("Posture assistance requires timed residual Jump commands")
        if "residual" in j and (type(j["residual"]) is not bool or "mix" not in j
                or j.get("link_m") not in (.14, LEGS["link_m"]) or not j.get("push_kd")):
            raise ScenarioValidationError("Residual Jump requires the 140 mm MIT mixed scenario")
        if "mix" in j:
            mix = j["mix"]
            if not isinstance(mix,dict) or set(mix)!={"percent","radius_m"}:
                raise ScenarioValidationError("Invalid mixed exercises")
            parts = mix["percent"]
            focus = j.get("universal", {}).get("focus")
            if (not isinstance(parts,list) or len(parts)!=9 or
                any(type(v) is not int or v<0 for v in parts) or sum(parts)!=100 or
                (parts[7] != 100 if focus in ("reach_flat", "reach_terrain") else
                 (parts[4] + parts[5] == 0 or parts[8] == 0 or parts[4]+parts[5]+parts[8] != 100)
                 if focus == "jump_follow" else
                 (parts[4]<(5 if "universal" in j else 30) or min(parts[:4]+parts[6:])<5) if j.get("residual")
                 else (min(parts[:4]+[parts[6]])<10 or sum(parts[:4])<55)) or
                type(mix["radius_m"]) not in (float,int) or not 0<mix["radius_m"]<1.5 or
                not j.get("z_interval_s") or
                any(weights.get(k,WEIGHTS[k])<=0 for k in ("height_fine_m","height_wide_m"))):
                raise ScenarioValidationError("Invalid mixed exercise proportions, radius or height scales")
    if "terrain_seed" in document:
        moving = ("stationary_target" not in document and document.get("id") == "follow-point-v1"
                  and {"pursuit_recovery", "group_weights"} <= document.keys())
        if (type(document["terrain_seed"]) is not int or document["terrain_seed"] < 0
                or (not moving and document.get("adaptive_reach_rewards") != "return_v4")
                or document.get("target_spawn_radius_m", [0, 100])[1] > 15
                or document.get("ppo_objectives")):
            raise ScenarioValidationError("terrain_seed requires single-critic ReachPoint or staged FollowPoint within 15 m")
    if "stationary_target" in document:
        goal = document["stationary_target"]
        if (document.get("id") != "follow-point-v1" or "group_weights" not in document or not isinstance(goal, dict)
                or set(goal) - {"roll_reward_gate", "braking_radius_m", "heading_penalty", "orbit_penalty", "hold_bonus",
                                "height_target_m", "height_penalty", "stopping_multiplier", "roll_penalty",
                                "level_bonus", "first_entry_bonus", "zone_reward_per_s", "zone_exit_penalty",
                                "stall_penalty_per_s", "direction_exponent", "fresh_approach_multiplier"}
                != {"radius_m","max_speed_m_s","max_yaw_rate_rad_s","hold_s","deadline_s"}
                or ("height_target_m" in goal) != ("height_penalty" in goal)
                or ({"stall_penalty_per_s", "fresh_approach_multiplier", "stopping_multiplier"}.intersection(goal) and "braking_radius_m" not in goal)
                or ({"heading_penalty", "orbit_penalty", "hold_bonus", "height_penalty", "roll_penalty",
                                "level_bonus", "first_entry_bonus", "zone_reward_per_s", "zone_exit_penalty",
                                "stall_penalty_per_s", "direction_exponent", "fresh_approach_multiplier"}.intersection(goal)
                    and document.get("adaptive_reach_rewards") != "return_v4")
                or not isinstance(goal.get("roll_reward_gate", False), bool)
                or (goal.get("roll_reward_gate") and "roll_penalty" not in goal)
                or not all(type(v) in (float,int) and math.isfinite(v) and v > 0
                           for k, v in goal.items() if k != "roll_reward_gate")
                or ("braking_radius_m" in goal and (goal["braking_radius_m"] <= goal["radius_m"]
                                                   or document.get("adaptive_reach_rewards") != "return_v4"))
                or goal["hold_s"] >= goal["deadline_s"]):
            raise ScenarioValidationError("invalid stationary_target settings")
    if "full_speed_distance_m" in document:
        distance = document["full_speed_distance_m"]
        if (("stationary_target" not in document and "terrain_seed" not in document)
                or type(distance) not in (float, int) or not math.isfinite(distance)
                or distance <= document.get("stationary_target", {}).get("radius_m", 0.)):
            raise ScenarioValidationError("full_speed_distance_m must exceed the target radius")
    if "target_spawn_radius_m" in document:
        radius = document["target_spawn_radius_m"]
        if (document.get("id") != "follow-point-v1" or not isinstance(radius, list) or len(radius) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in radius)
                or not 0 <= radius[0] <= radius[1]):
            raise ScenarioValidationError("target_spawn_radius_m requires [minimum, maximum] in metres")
    if "far_speed_reward_boost" in document:
        boost = document["far_speed_reward_boost"]
        if (document.get("adaptive_reach_rewards") != "return_v4"
                or type(boost) not in (int, float) or not 0 <= boost <= 1.5):
            raise ScenarioValidationError("far_speed_reward_boost requires return_v4 and a value in [0, 1.5]")
    if "adaptive_reach_rewards" in document and (
        (type(document["adaptive_reach_rewards"]) is not bool and document["adaptive_reach_rewards"] not in ("progress_v2", "hold_v3", "return_v4"))
        or not {"stationary_target", "group_weights"} <= document.keys()
    ):
        raise ScenarioValidationError("adaptive_reach_rewards requires stationary_target and group_weights")
    if "vary_early_routes" in document and (type(document["vary_early_routes"]) is not bool or "group_weights" not in document):
        raise ScenarioValidationError("vary_early_routes requires a staged scenario and a boolean")
    if "leg_posture" in document:
        p = document["leg_posture"]
        if not (isinstance(p, dict) and set(p) == {"weight","neutral_deg","maneuver_deg"} and all(type(v) in (float,int) and math.isfinite(v) for v in p.values()) and 0 <= p["weight"] <= 1 and 0 <= p["neutral_deg"] < p["maneuver_deg"] <= 10 and "group_weights" in document):
            raise ScenarioValidationError("invalid leg_posture settings")
    if "ppo_objectives" in document or "ppo_passes" in document:
        objectives = document.get("ppo_objectives")
        passes = document.get("ppo_passes")
        if (not isinstance(objectives, dict) or not objectives or
                any(not name.isidentifier() or not isinstance(terms, list) or not terms or
                    any(not isinstance(term, str) or not term for term in terms) or
                    len(terms) != len(set(terms)) for name, terms in objectives.items()) or
                not isinstance(passes, list) or not all(isinstance(p, str) for p in passes) or
                set(passes) != set(objectives)):
            raise ScenarioValidationError("ppo_passes must schedule every named PPO objective")
    if "group_weights" in document:
        weights = document["group_weights"]
        if (document.get("id") != "follow-point-v1" or not isinstance(weights, dict)
                or set(weights) != {"balance", "movement", "direction", "pursuit", "smoothness"}
                or any(not isinstance(row, list) or len(row) != 4 or
                       any(type(v) not in (int, float) or not 0 <= v <= 1 for v in row)
                       for row in weights.values())
                or any(abs(sum(column)-1) > 1e-6 for column in zip(*weights.values()))):
            raise ScenarioValidationError("invalid four-stage pursuit reward weights")
    if "observe_target_bearing" in document and (
        document.get("id") != "follow-point-v1" or type(document["observe_target_bearing"]) is not bool
    ):
        raise ScenarioValidationError("observe_target_bearing requires a boolean in FollowPoint")
    if "pursuit_limits" in document:
        limits = document["pursuit_limits"]
        keys = {"fade_start_m", "fade_end_m", "lost_distance_m", "lost_duration_s"}
        if document.get("id") != "follow-point-v1" or not isinstance(limits, dict) or set(limits) != keys:
            raise ScenarioValidationError("invalid follow-point pursuit_limits")
        if not all(type(v) in (float, int) and math.isfinite(v) for v in limits.values()):
            raise ScenarioValidationError("pursuit_limits must contain finite numbers")
        if not (0 <= limits["fade_start_m"] < limits["fade_end_m"] <= limits["lost_distance_m"]
                and limits["lost_duration_s"] > 0):
            raise ScenarioValidationError("invalid pursuit distance thresholds or lost duration")
    if "pursuit_recovery" in document:
        settings = document["pursuit_recovery"]
        keys = {"window_s", "closing_speed_m_s", "approach_speed_m_s", "full_bonus_speed_m_s",
                "inner_radius_m", "max_penalty_refund"}
        burst_keys = {"burst_ramp_s", "burst_min_m_s", "burst_max_m_s", "burst_hold_s"}
        if ("pursuit_limits" not in document or not isinstance(settings, dict)
                or set(settings) - {"speed_scale", "early_burst_bonus_m_s"} not in (keys, keys | burst_keys)
                or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in settings.values())
                or settings["max_penalty_refund"] >= 1
                or settings["inner_radius_m"] >= document["pursuit_limits"]["fade_end_m"]):
            raise ScenarioValidationError("invalid pursuit_recovery settings")
        if "burst_ramp_s" in settings and (
            settings["burst_ramp_s"] + settings["burst_hold_s"] > 5
            or not .45 < settings["burst_min_m_s"] <= settings["burst_max_m_s"]
        ):
            raise ScenarioValidationError("invalid pursuit burst speed or duration")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ScenarioValidationError(
            f"unsupported schema_version {document.get('schema_version')}; expected {SCHEMA_VERSION}"
        )
    if not isinstance(document.get("id"), str) or not document["id"]:
        raise ScenarioValidationError("document.id is required")
    if document.get("family") not in {"stand", "drive", "jump_land", "get_up"}:
        raise ScenarioValidationError("document.family is invalid")
    if "collapse_dwell_s" in document:
        dwell = document["collapse_dwell_s"]
        if isinstance(dwell, bool) or not isinstance(dwell, (int, float)) or not math.isfinite(dwell) or dwell <= 0:
            raise ScenarioValidationError("collapse_dwell_s must be a positive finite duration")
    scenarios = _array(document.get("scenarios"), "scenarios")
    if not scenarios:
        raise ScenarioValidationError("at least one scenario is required")
    ids: set[str] = set()
    for scenario_index, scenario_value in enumerate(scenarios):
        context = f"scenarios[{scenario_index}]"
        scenario = _object(scenario_value, context)
        _keys(scenario, {"id", "weight", "topology", "spawn", "phases", "rewards", "counters", "success", "termination"}, context)
        scenario_id = scenario.get("id")
        if not isinstance(scenario_id, str) or not scenario_id or scenario_id in ids:
            raise ScenarioValidationError(f"{context}.id must be unique")
        ids.add(scenario_id)
        weight = float(scenario.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ScenarioValidationError(f"{context}.weight must be positive")
        topology = _array(scenario.get("topology", []), f"{context}.topology")
        object_ids: set[str] = set()
        for object_index, object_value in enumerate(topology):
            obj_context = f"{context}.topology[{object_index}]"
            obj = _object(object_value, obj_context)
            _keys(obj, {"id", "type", "asset", "asset_geom", "position", "rotation_deg", "size", "friction", "active", "motion"}, obj_context)
            object_id = obj.get("id")
            if not isinstance(object_id, str) or not object_id or object_id in object_ids:
                raise ScenarioValidationError(f"{obj_context}.id must be unique")
            object_ids.add(object_id)
            kind = obj.get("type")
            if kind not in PRIMITIVES and kind != "mjcf_asset":
                raise ScenarioValidationError(f"unsupported primitive {kind!r}")
            if kind == "mjcf_asset":
                asset = path.parent / str(obj.get("asset", ""))
                if not asset.is_file() or not obj.get("asset_geom"):
                    raise ScenarioValidationError(f"{obj_context} requires asset and asset_geom")
            _vector(obj.get("position", [0, 0, 0]), 3, f"{obj_context}.position")
            _vector(obj.get("rotation_deg", [0, 0, 0]), 3, f"{obj_context}.rotation_deg")
            _vector(obj.get("size", [0.1, 0.1, 0.1]), 3, f"{obj_context}.size")
            _distribution(obj.get("friction", 1.0), f"{obj_context}.friction")
            _distribution(obj.get("active", 1.0), f"{obj_context}.active")
            if "motion" in obj:
                _motion(obj["motion"], f"{obj_context}.motion")
        spawn = _object(scenario.get("spawn", {}), f"{context}.spawn")
        _keys(spawn, {"position", "rotation_deg", "linear_velocity", "angular_velocity", "ground_on"}, f"{context}.spawn")
        if "ground_on" in spawn:
            floor = next((o for o in topology if o["id"] == spawn["ground_on"]), None)
            if (not floor or floor["type"] != "box" or floor.get("motion")
                    or floor.get("rotation_deg", [0, 0, 0]) != [0, 0, 0] or floor.get("active", 1) != 1):
                raise ScenarioValidationError("ground_on requires an active horizontal static box")
        for key in ("position", "rotation_deg", "linear_velocity", "angular_velocity"):
            _vector(spawn.get(key, [0, 0, 0]), 3, f"{context}.spawn.{key}")
        phases = _array(scenario.get("phases"), f"{context}.phases")
        if not phases:
            raise ScenarioValidationError(f"{context} requires phases")
        phase_ids: set[str] = set()
        for phase_index, phase_value in enumerate(phases):
            phase_context = f"{context}.phases[{phase_index}]"
            phase = _object(phase_value, phase_context)
            _keys(phase, {"id", "command", "events", "until", "next", "hold_s", "easy_hold_s", "timeout_s"}, phase_context)
            phase_id = phase.get("id")
            if not isinstance(phase_id, str) or not phase_id or phase_id in phase_ids:
                raise ScenarioValidationError(f"{phase_context}.id must be unique")
            phase_ids.add(phase_id)
            _vector(phase.get("command", [0, 0, 0]), 3, f"{phase_context}.command")
            if len(phase.get("events", [])) > 16:
                raise ScenarioValidationError(f"{phase_context} supports up to 16 events per phase")
            for event_index, event in enumerate(_array(phase.get("events", []), f"{phase_context}.events")):
                event = _object(event, f"{phase_context}.events[{event_index}]")
                _keys(event, {"operator", "at_s", "parameters"}, f"{phase_context}.events[{event_index}]")
                if event.get("operator") not in EVENT_OPERATORS:
                    raise ScenarioValidationError(f"unknown event operator {event.get('operator')!r}")
            _condition(phase.get("until", {"operator": "timer", "value": 20.0}), f"{phase_context}.until")
        for phase in phases:
            if "next" in phase and phase["next"] not in phase_ids:
                raise ScenarioValidationError(f"{context}: unknown next phase {phase['next']!r}")
            if "easy_hold_s" in phase and "hold_s" not in phase:
                raise ScenarioValidationError(f"{context}.easy_hold_s requires hold_s")
            for key in ("hold_s", "easy_hold_s", "timeout_s"):
                if key in phase:
                    value = phase[key]
                    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                        raise ScenarioValidationError(f"{context}.{key} must be a positive duration")
        for reward_name, weight in _object(scenario.get("rewards", {}), f"{context}.rewards").items():
            if reward_name not in REWARD_OPERATORS or not math.isfinite(float(weight)):
                raise ScenarioValidationError(f"invalid reward {reward_name!r}")
        counter_ids: set[str] = set()
        for counter_index, counter_value in enumerate(
            _array(scenario.get("counters", []), f"{context}.counters")
        ):
            counter_context = f"{context}.counters[{counter_index}]"
            counter = _object(counter_value, counter_context)
            _keys(
                counter,
                {
                    "id", "when", "mode", "increment", "reward", "maximum",
                    "aggregation", "reset", "cooldown_s", "debounce_s",
                    "max_triggers",
                },
                counter_context,
            )
            counter_id = counter.get("id")
            if not isinstance(counter_id, str) or not counter_id or counter_id in counter_ids:
                raise ScenarioValidationError(f"{counter_context}.id must be unique")
            counter_ids.add(counter_id)
            _condition(counter.get("when"), f"{counter_context}.when")
            if counter.get("mode", "rising_edge") not in COUNTER_MODES:
                raise ScenarioValidationError(f"invalid counter mode in {counter_context}")
            if counter.get("aggregation", "sum") not in COUNTER_AGGREGATIONS:
                raise ScenarioValidationError(f"invalid counter aggregation in {counter_context}")
            if counter.get("reset", "episode") not in COUNTER_RESETS:
                raise ScenarioValidationError(f"invalid counter reset in {counter_context}")
            for key in (
                "increment", "reward", "maximum", "cooldown_s", "debounce_s",
                "max_triggers",
            ):
                if key in counter and not math.isfinite(float(counter[key])):
                    raise ScenarioValidationError(f"{counter_context}.{key} must be finite")
            if float(counter.get("cooldown_s", 0.0)) < 0 or float(counter.get("debounce_s", 0.0)) < 0:
                raise ScenarioValidationError(f"{counter_context} timing cannot be negative")
            if "max_triggers" in counter and int(counter["max_triggers"]) <= 0:
                raise ScenarioValidationError(f"{counter_context}.max_triggers must be positive")
        _condition(scenario.get("success", {"operator": "timer", "value": 20}), f"{context}.success")
        _condition(scenario.get("termination", {"operator": "fallen"}), f"{context}.termination")
        referenced_objects: set[str] = set()
        for obj in topology:
            motion = obj.get("motion", {})
            if "activation" in motion:
                referenced_objects.update(_condition_object_references(motion["activation"]))
        for phase in phases:
            referenced_objects.update(_condition_object_references(phase["until"]))
        for counter in scenario.get("counters", []):
            referenced_objects.update(_condition_object_references(counter["when"]))
        referenced_objects.update(_condition_object_references(
            scenario.get("success", {"operator": "timer", "value": 20})
        ))
        referenced_objects.update(_condition_object_references(
            scenario.get("termination", {"operator": "fallen"})
        ))
        missing_objects = referenced_objects - object_ids
        if missing_objects:
            raise ScenarioValidationError(
                f"{context} conditions reference unknown objects {sorted(missing_objects)}"
            )
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return ScenarioProgram(path, document, hashlib.sha256(canonical.encode()).hexdigest())


def _nominal(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return float(value[len(value) // 2])
    return float(value["nominal"])


def distribution_bounds(value: Any) -> tuple[float, float, float, bool]:
    """Expose validated scalar distribution data to the safe runtime."""
    if isinstance(value, (int, float)):
        scalar = float(value)
        return scalar, scalar, scalar, True
    if isinstance(value, list):
        return float(value[0]), _nominal(value), float(value[-1]), True
    return (
        float(value["min"]),
        float(value["nominal"]),
        float(value["max"]),
        bool(value.get("enabled", True)),
    )


def _asset_geom(path: Path, name: str) -> ET.Element:
    root = ET.parse(path).getroot()
    geom = root.find(f".//geom[@name='{name}']")
    if geom is None:
        raise ScenarioValidationError(f"asset {path} has no geom {name!r}")
    return geom


def compile_scene_spec(program: ScenarioProgram) -> mujoco.MjSpec:
    """Compile the union topology; activation remains a per-world model field."""
    if "universal" in program.document.get("jump",{}):
        from .terrain import terrain_spec
        profile = program.document["jump"]["universal"]
        if "ditch" in profile:
            from .ditch import add_banks
            terrain = terrain_spec(profile["terrain_seed"], universal=True, flat="mopd" not in profile, recovery=True)
            return add_banks(terrain, profile["ditch"].get("stairs"))
        return terrain_spec(profile["terrain_seed"], universal=True,
                            flat=profile.get("focus") == "reach_flat", recovery=bool(profile.get("get_up")))
    if "terrain_seed" in program.document:
        from .terrain import terrain_spec
        return terrain_spec(program.document["terrain_seed"])
    geoms: list[str] = []
    for scenario in program.document["scenarios"]:
        for obj in scenario.get("topology", []):
            repeat = 16 if obj["type"] == "rough_grid" else 1
            for index in range(repeat):
                name = f"dsl_{scenario['id']}_{obj['id']}" + (f"_{index:02d}" if repeat > 1 else "")
                kind = obj["type"]
                attributes: dict[str, str] = {}
                if kind == "mjcf_asset":
                    source = _asset_geom(program.source.parent / obj["asset"], obj["asset_geom"])
                    attributes.update(source.attrib)
                    attributes.pop("name", None)
                    kind = attributes.pop("type", "box")
                if kind in {"ramp", "platform", "rough_grid"}:
                    kind = "box"
                size = " ".join(str(_nominal(x)) for x in obj.get("size", [0.1, 0.1, 0.1]))
                attributes.update({
                    "name": name, "type": kind, "pos": "0 0 -10", "size": size,
                    "friction": f"{_nominal(obj.get('friction', 1.0))} 0.004 0.0001",
                    "rgba": "0.45 0.50 0.56 1",
                })
                geoms.append("<geom " + " ".join(f'{key}="{value}"' for key, value in attributes.items()) + "/>")
    xml = (
        '<mujoco model="steadybot_dsl_scene"><default><geom solref="0.008 1" '
        'solimp="0.92 0.98 0.002"/></default><worldbody><body name="task_objects" '
        'mocap="true">' + "".join(geoms) + "</body></worldbody></mujoco>"
    )
    return mujoco.MjSpec.from_string(xml)


def discover_scenario_programs(root: Path = Path("config/scenarios")) -> tuple[ScenarioProgram, ...]:
    return tuple(load_scenario_program(path) for path in sorted(root.glob("*.json")))
