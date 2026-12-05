import json
from pathlib import Path
import tempfile

import mujoco
import pytest

from steadybot.entrypoints.scenario import _starter_document
from steadybot.training.mjlab_pipeline.scenario_dsl import (
    ScenarioValidationError,
    compile_scene_spec,
    discover_scenario_programs,
    load_scenario_program,
)


@pytest.mark.parametrize("family", ("stand", "drive", "jump_land", "get_up"))
def test_constructor_starter_is_valid_for_every_family(tmp_path: Path, family: str):
    path = tmp_path / f"{family}.json"
    path.write_text(json.dumps(_starter_document(family)), encoding="utf-8")
    program = load_scenario_program(path)
    assert program.document["family"] == family
    assert program.document["scenarios"][0]["counters"][0]["id"] == "base_obstacle_hits"
    assert compile_scene_spec(program).compile().ngeom > 0


def test_all_builtin_scenario_programs_validate_and_compile_deterministically():
    programs = discover_scenario_programs()
    assert {p.document["family"] for p in programs} == {"stand", "drive", "jump_land", "get_up"}
    for program in programs:
        assert load_scenario_program(program.source).digest == program.digest
        model = compile_scene_spec(program).compile()
        assert model.ngeom > 0


def test_inheritance_and_new_scenario_need_no_python(tmp_path: Path):
    parent = tmp_path / "parent.json"
    parent.write_text(Path("config/scenarios/stand.json").read_text(), encoding="utf-8")
    child = tmp_path / "child.json"
    document = json.loads(parent.read_text())
    document = {
        "extends": "parent.json",
        "id": "custom-stand",
        "scenarios": [document["scenarios"][0] | {"id": "my_new_stand"}],
    }
    child.write_text(json.dumps(document), encoding="utf-8")
    program = load_scenario_program(child)
    assert program.scenario_names == ("my_new_stand",)
    assert mujoco.mj_name2id(compile_scene_spec(program).compile(), mujoco.mjtObj.mjOBJ_GEOM,
                            "dsl_my_new_stand_floor") >= 0


def test_dsl_rejects_code_and_unknown_operators(tmp_path: Path):
    document = json.loads(Path("config/scenarios/stand.json").read_text())
    document["scenarios"][0]["phases"][0]["until"] = {"operator": "python", "value": "os.system('x')"}
    path = tmp_path / "unsafe.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ScenarioValidationError, match="unknown condition operator"):
        load_scenario_program(path)


def test_dsl_accepts_moving_objects_and_named_contact_counters(tmp_path: Path):
    document = json.loads(Path("config/scenarios/stand.json").read_text())
    scenario = document["scenarios"][0]
    scenario["topology"][0]["motion"] = {
        "operator": "oscillate",
        "axis": [1, 0, 0],
        "amplitude": 0.25,
        "period_s": 2.0,
    }
    scenario["counters"] = [{
        "id": "base_hits_floor",
        "when": {
            "operator": "contact",
            "robot_parts": ["base"],
            "objects": ["floor"],
        },
        "mode": "rising_edge",
        "increment": 1,
        "reward": -3,
    }]
    scenario["termination"] = {
        "operator": "counter", "counter": "base_hits_floor", "min": 2
    }
    path = tmp_path / "moving.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    program = load_scenario_program(path)
    assert program.document["scenarios"][0]["counters"][0]["reward"] == -3


def test_dsl_accepts_waypoints_activation_rotation_and_event_controls(tmp_path: Path):
    document = json.loads(Path("config/scenarios/stand.json").read_text())
    scenario = document["scenarios"][0]
    scenario["topology"][0]["motion"] = {
        "operator": "waypoints",
        "points": [[0, 0, 0], [0.4, 0, 0], [0.4, 0.3, 0]],
        "speed": [0.1, 0.2],
        "loop": "ping_pong",
        "start_delay_s": 0.25,
        "activation": {"operator": "timer", "value": 1.0},
    }
    scenario["topology"].append({
        "id": "turnstile", "type": "box", "position": [0.5, 0, 0.2],
        "size": [0.02, 0.3, 0.02],
        "motion": {
            "operator": "rotate", "axis": [0, 0, 1],
            "angular_speed_deg_s": 45, "start_delay_s": 0.5,
        },
    })
    scenario["counters"] = [{
        "id": "leave_zone",
        "when": {"operator": "zone", "center": [0, 0, 0.2], "size": [1, 1, 1]},
        "mode": "falling_edge", "increment": 2, "reward": -1,
        "aggregation": "sum", "reset": "phase", "cooldown_s": 0.2,
        "debounce_s": 0.04, "max_triggers": 3,
    }, {
        "id": "airborne",
        "when": {"operator": "airborne"}, "mode": "rising_edge",
    }, {
        "id": "distance",
        "when": {"operator": "distance_traveled", "min": 0.5}, "mode": "once",
    }]
    path = tmp_path / "advanced.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    program = load_scenario_program(path)
    assert program.document["scenarios"][0]["topology"][0]["motion"]["loop"] == "ping_pong"
    assert program.document["scenarios"][0]["counters"][0]["max_triggers"] == 3
