"""Validate, discover, and preview SteadyBot JSON scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from steadybot.training.mjlab_pipeline.scenario_dsl import (
    ScenarioValidationError,
    compile_scene_spec,
    discover_scenario_programs,
    load_scenario_program,
)


def _starter_document(family: str) -> dict:
    """A valid editable scene with motion and a part-specific PPO counter."""
    command = [0.25, 0, 0] if family == "drive" else [0, 0, 0]
    return {
        "schema_version": 1,
        "id": "steadybot-custom-scene",
        "family": family,
        "scenarios": [{
            "id": "custom_scene",
            "weight": 1,
            "topology": [
                {"id": "floor", "type": "box", "position": [0, 0, -0.05],
                 "size": [5, 5, 0.05]},
                {"id": "moving_obstacle", "type": "box", "position": [0.8, 0, 0.2],
                 "size": [0.04, 0.18, 0.2],
                 "motion": {"operator": "waypoints",
                            "points": [[0, -0.2, 0], [0, 0.2, 0]],
                            "speed": 0.2, "loop": "ping_pong",
                            "start_delay_s": 0.5}},
            ],
            "spawn": {},
            "phases": [{"id": "run", "command": command,
                        "until": {"operator": "timer", "value": 20}}],
            "counters": [{
                "id": "base_obstacle_hits",
                "when": {"operator": "contact", "robot_parts": ["base"],
                         "objects": ["moving_obstacle"]},
                "mode": "rising_edge", "increment": 1, "reward": -5,
                "maximum": 10, "cooldown_s": 0.2, "debounce_s": 0.02,
                "max_triggers": 10, "aggregation": "sum", "reset": "episode",
            }],
            "rewards": {
                "camera_horizon": 7, "angular_stability": 2.5,
                "attitude_l2": -20, "angular_motion_l2": -0.75,
                "vertical_stability": 2, "vertical_motion_l2": -3,
                "leg_symmetry": 1.5, "leg_asymmetry_l2": -3,
                "custom_counters": 1, "action_rate": -0.12,
            },
            "success": {"operator": "timer", "value": 20},
            "termination": {"operator": "fallen"},
        }],
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="steadybot-scenario")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("file", type=Path)
    subparsers.add_parser("list")
    init = subparsers.add_parser("init", help="create an editable validated starter scene")
    init.add_argument("file", type=Path)
    init.add_argument(
        "--family", choices=("stand", "drive", "jump_land", "get_up"),
        default="stand",
    )
    edit = subparsers.add_parser("edit", help="edit a course and run a seeded checkpoint trial")
    edit.add_argument("file", type=Path)
    edit.add_argument("--family", choices=("stand","drive","get_up","jump_land"), default="drive")
    preview = subparsers.add_parser("preview")
    preview.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "edit":
            from .scenario_editor import edit_course
            edit_course(args.file, args.family)
            return
        if args.command == "init":
            if args.file.exists():
                parser.error(f"refusing to overwrite existing file: {args.file}")
            args.file.parent.mkdir(parents=True, exist_ok=True)
            args.file.write_text(
                json.dumps(_starter_document(args.family), indent=2) + "\n",
                encoding="utf-8",
            )
            # Load it through the same strict validator before reporting success.
            program = load_scenario_program(args.file)
            print(f"created {args.file} [{program.digest[:12]}]")
            return
        if args.command == "list":
            for program in discover_scenario_programs():
                print(f"{program.document['id']}: {', '.join(program.scenario_names)} [{program.digest[:12]}]")
            return
        program = load_scenario_program(args.file)
        model = compile_scene_spec(program).compile()
        print(json.dumps({
            "valid": True,
            "schema_version": program.document["schema_version"],
            "id": program.document["id"],
            "family": program.document["family"],
            "scenarios": program.scenario_names,
            "fixed_topology_geoms": model.ngeom,
            "hash": program.digest,
        }, indent=2))
        if args.command == "preview":
            import mujoco
            import mujoco.viewer
            data = mujoco.MjData(model)
            mujoco.viewer.launch(model, data)
    except (OSError, ValueError, ScenarioValidationError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
