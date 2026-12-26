"""Runtime compiler for the safe JSON scenario DSL.

All functions operate on batched MuJoCo-Warp model/data rows.  No expression,
module name, or callable is ever loaded from JSON.
"""

from __future__ import annotations

from functools import partial
import math
import re
from typing import Any

import torch
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .scenario_dsl import ScenarioProgram, compile_scene_spec, distribution_bounds
from .world_rng import uniform_batch


def get_scenario_objects_cfg(program: ScenarioProgram) -> EntityCfg:
    return EntityCfg(spec_fn=partial(compile_scene_spec, program))


def _sample_batch(
    env, ids: torch.Tensor, counters: torch.Tensor, salt: int, value: Any
) -> torch.Tensor:
    low, nominal, high, enabled = distribution_bounds(value)
    if not enabled or low == high:
        return torch.full((ids.numel(),), nominal, device=env.device)
    return uniform_batch(env, ids, counters, salt, low, high)


def _quat_xyz_deg_batch(values: torch.Tensor) -> torch.Tensor:
    angles = torch.deg2rad(values)
    return quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2])


def _runtime_scenarios(program_document: dict[str, Any]) -> list[dict[str, Any]]:
    return program_document["scenarios"]


def _reset_topology(env, asset_cfg, program_document):
    entity = env.scene[asset_cfg.name]
    geom_ids = entity.indexing.geom_ids[asset_cfg.geom_ids].to(dtype=torch.long)
    if program_document.get("jump", {}).get("universal", {}).get("get_up"):
        # The recovery plane is a physical substitute for the same DSL floor.
        plane = env.sim.mj_model.geom("task_objects/dsl_recovery_floor").id
        geom_ids = geom_ids[geom_ids != plane]
    if "ditch" in program_document.get("jump", {}).get("universal", {}):
        geom_ids = geom_ids[geom_ids == env.sim.mj_model.geom("task_objects/dsl_jump_floor").id]
    geom_names_list: list[str] = []
    for scenario in _runtime_scenarios(program_document):
        for obj in scenario.get("topology", []):
            repeat = 16 if obj["type"] == "rough_grid" else 1
            geom_names_list.extend(
                f"dsl_{scenario['id']}_{obj['id']}" + (f"_{index:02d}" if repeat > 1 else "")
                for index in range(repeat)
            )
    geom_names = tuple(geom_names_list)
    from .moving_objects import MovingObjectBinding, motion_entities
    moving = {name for name, *_ in motion_entities(program_document)}
    if moving:
        import mujoco
        mj_model = env.sim.mj_model
        bindings = {}
        resolved = []
        for index, name in enumerate(geom_names):
            prefix = f"motion_{name}/" if name in moving else "task_objects/"
            geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, prefix + name)
            if geom_id < 0:
                raise RuntimeError(f"Unresolved scenario geometry {prefix}{name}")
            resolved.append(geom_id)
            if name in moving:
                bindings[index] = MovingObjectBinding.from_model(mj_model, prefix)
        geom_ids = torch.tensor(resolved, device=env.device, dtype=torch.long)
        env.steadybot_motion_bindings = bindings
        env.steadybot_geom_name_map = dict(zip(geom_names, resolved, strict=True))
    if len(geom_names) != len(geom_ids):
        raise RuntimeError(
            f"DSL topology/index mismatch: {len(geom_names)} names for {len(geom_ids)} geoms"
        )
    name_to_id = dict(zip(geom_names, geom_ids.tolist(), strict=True))
    return geom_ids, name_to_id


@requires_model_fields(
    "geom_pos", "geom_quat", "geom_size", "geom_friction", "geom_rbound", "geom_aabb"
)
def randomize_scenario_worlds(
    env,
    env_ids: torch.Tensor | None,
    program_document: dict[str, Any],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("task_objects", geom_names=("dsl_.*",)),
) -> None:
    """Select, restore, and independently randomize only the requested worlds."""
    ids = (torch.arange(env.num_envs, device=env.device, dtype=torch.long)
           if env_ids is None else env_ids.to(env.device, dtype=torch.long))
    from .moving_objects import write_motion_target
    cached = getattr(env, "_steadybot_reset_topology", None)
    if cached is None or cached[0] is not program_document or cached[1] is not asset_cfg:
        geom_ids, name_to_id = _reset_topology(env, asset_cfg, program_document)
        env._steadybot_reset_topology = (program_document, asset_cfg, geom_ids, name_to_id)
        env._reset_constants = (
            torch.tensor([0., 0., -10.], device=env.device),
            torch.tensor([1., 0., 0., 0.], device=env.device),
            torch.tensor([1., .004, .0001], device=env.device),
            torch.tensor([float(item.get("weight", 1.)) for item in program_document["scenarios"]],
                         device=env.device).cumsum(0),
        )
    else:
        _, _, geom_ids, name_to_id = cached
    model = env.sim.model
    env_grid, geom_grid = torch.meshgrid(ids, geom_ids, indexing="ij")
    position, rotation, friction, cumulative = env._reset_constants
    model.geom_pos[env_grid, geom_grid] = position
    model.geom_size[env_grid, geom_grid] = 0.001
    model.geom_quat[env_grid, geom_grid] = rotation
    model.geom_friction[env_grid, geom_grid] = friction

    counters = getattr(env, "steadybot_episode_counters", None)
    if counters is None:
        counters = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    counters[ids] += 1
    env.steadybot_episode_counters = counters
    if not hasattr(env, "steadybot_finished_phase"):
        env.steadybot_finished_phase = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        env.steadybot_finished_scenario = torch.full_like(env.steadybot_finished_phase, -1)
    if hasattr(env, "steadybot_phase_index"):
        env.steadybot_finished_phase[ids] = env.steadybot_phase_index[ids]
        env.steadybot_finished_scenario[ids] = env.steadybot_scenario_ids[ids]
    if not hasattr(env, "steadybot_scenario_ids"):
        env.steadybot_scenario_ids = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    scenario_ids = env.steadybot_scenario_ids
    if not hasattr(env, "steadybot_task_parameters"):
        env.steadybot_task_parameters = torch.zeros((env.num_envs, 8), device=env.device)
    parameters = env.steadybot_task_parameters
    scenarios = _runtime_scenarios(program_document)
    difficulty = getattr(env, "steadybot_curriculum_level", 1.0)

    if not hasattr(env, "steadybot_episode_difficulty"):
        env.steadybot_episode_difficulty = torch.ones(env.num_envs, device=env.device)
    env.steadybot_episode_difficulty[ids] = difficulty
    if len(scenarios) == 1:
        # Counter-based random streams don't depend on skipped draws. Avoid
        # a dynamic GPU gather for the common single-scenario reset.
        scenario_ids[ids] = 0
        subsets = [ids]
    else:
        scenario_weights = [float(s.get("weight", 1.0)) for s in scenarios]
        draws = uniform_batch(env, ids, counters[ids], 410, 0.0, sum(scenario_weights))
        scenario_ids[ids] = torch.bucketize(draws, cumulative).clamp_(max=len(scenarios) - 1)
        assigned = scenario_ids[ids]
        subsets = [ids[assigned == index] for index in range(len(scenarios))]
    parameters[ids] = 0.0
    parameters[ids, 0] = scenario_ids[ids].float()

    for selected_ids, scenario in zip(subsets, scenarios, strict=True):
        if selected_ids.numel() == 0:
            continue
        selected_counters = counters[selected_ids]
        parameter_cursor = 1
        for object_index, obj in enumerate(scenario.get("topology", [])):
            if "active" in obj:
                active_draw = _sample_batch(env, selected_ids, selected_counters, 420 + object_index, obj["active"])
                active_ids = selected_ids[active_draw >= 0.5]
                active_counters = counters[active_ids]
            else:
                active_ids, active_counters = selected_ids, selected_counters
            repeat = 16 if obj["type"] == "rough_grid" else 1
            if active_ids.numel():
                prefix = f"dsl_{scenario['id']}_{obj['id']}"
                worlds = active_ids
                if repeat > 1:
                    grids = env.__dict__.setdefault("_steadybot_grid_indices", {})
                    if prefix not in grids:
                        grids[prefix] = torch.tensor(
                            [name_to_id[f"{prefix}_{index:02d}"] for index in range(repeat)], device=env.device)
                    cell = torch.arange(repeat, device=env.device).repeat(worlds.numel())
                    # Keep cells contiguous per world so each height retains its original RNG stream.
                    geom_id = grids[prefix][cell]
                    active_ids = worlds.repeat_interleave(repeat)
                    active_counters = active_counters.repeat_interleave(repeat)
                else:
                    geom_id = name_to_id[prefix]
                    cell = 0
                pos = torch.stack([
                    _sample_batch(env, active_ids, active_counters,
                                  500 + object_index * 40 + axis, value)
                    for axis, value in enumerate(obj.get("position", [0, 0, 0]))
                ], dim=1)
                size = torch.stack([
                    _sample_batch(env, active_ids, active_counters,
                                  510 + object_index * 40 + axis + cell * 3, value)
                    for axis, value in enumerate(obj.get("size", [0.1, 0.1, 0.1]))
                ], dim=1)
                rotation = torch.stack([
                    _sample_batch(env, active_ids, active_counters,
                                  520 + object_index * 40 + axis, value)
                    for axis, value in enumerate(obj.get("rotation_deg", [0, 0, 0]))
                ], dim=1)
                if repeat > 1:
                    row, col = cell // 4, cell % 4
                    pos[:, 0] += ((row.double() - 1.5) * 2.05).float() * size[:, 0]
                    pos[:, 1] += ((col.double() - 1.5) * 2.05).float() * size[:, 1]
                    pos[:, 2] = size[:, 2]
                model.geom_pos[active_ids, geom_id] = pos
                model.geom_size[active_ids, geom_id] = size
                model.geom_quat[active_ids, geom_id] = _quat_xyz_deg_batch(rotation)
                friction = _sample_batch(
                    env, active_ids, active_counters, 530 + object_index,
                    obj.get("friction", 1.0),
                )
                model.geom_friction[active_ids, geom_id, 0] = friction
                model.geom_friction[active_ids, geom_id, 1] = 0.004
                model.geom_friction[active_ids, geom_id, 2] = 0.0001
                count = min(repeat, parameters.shape[1] - parameter_cursor)
                if count > 0:
                    parameters[worlds, parameter_cursor:parameter_cursor + count] = size[:, 2].view(-1, repeat)[:, :count]
            parameter_cursor += repeat

    if ("terrain_seed" in program_document or "universal" in program_document.get("jump",{})):
        model.geom_pos[env_grid, geom_grid] = 0.
        if not hasattr(env, "land_sizes"):
            env.land_sizes = torch.as_tensor(env.sim.mj_model.geom_size, device=env.device, dtype=model.geom_size.dtype)
        model.geom_size[env_grid, geom_grid] = env.land_sizes[geom_grid]
    else:
        size = model.geom_size[env_grid, geom_grid]
        model.geom_rbound[env_grid, geom_grid] = torch.linalg.vector_norm(size, dim=-1)
        model.geom_aabb[env_grid, geom_grid, 0] = 0.0
        model.geom_aabb[env_grid, geom_grid, 1] = size
    env.steadybot_scenario_ids = scenario_ids
    env.steadybot_scenario_program = program_document
    env.steadybot_task_parameters = parameters
    if not hasattr(env, "steadybot_phase_index"):
        env.steadybot_phase_index = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env.steadybot_phase_index[ids] = 0
    if not hasattr(env, "steadybot_phase_hold"):
        env.steadybot_phase_last_step = torch.full_like(env.steadybot_phase_index, -1)
        env.steadybot_phase_hold = torch.zeros_like(env.steadybot_phase_index)
        env.steadybot_course_complete = torch.zeros_like(env.steadybot_phase_index, dtype=torch.bool)
    env.steadybot_phase_last_step[ids] = -1
    env.steadybot_phase_hold[ids] = 0
    env.steadybot_course_complete[ids] = False
    if not hasattr(env, "steadybot_collapse_steps"):
        env.steadybot_collapse_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env.steadybot_collapse_steps[ids] = 0
    reset_standing_time(env, ids)
    if not hasattr(env, "steadybot_phase_start_step"):
        env.steadybot_phase_start_step = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    # MJLab clears episode_length_buf *after* reset events return.
    env.steadybot_phase_start_step[ids] = 0
    env.steadybot_dsl_geom_ids = geom_ids
    if not hasattr(env, "steadybot_dsl_geom_origins"):
        env.steadybot_dsl_geom_origins = torch.zeros((env.num_envs, len(geom_ids), 3), device=env.device)
    origins = env.steadybot_dsl_geom_origins
    origins[ids] = model.geom_pos[env_grid, geom_grid]
    env.steadybot_dsl_geom_origins = origins
    if not hasattr(env, "steadybot_dsl_geom_quat_origins"):
        env.steadybot_dsl_geom_quat_origins = torch.zeros((env.num_envs, len(geom_ids), 4), device=env.device)
    quat_origins = env.steadybot_dsl_geom_quat_origins
    quat_origins[ids] = model.geom_quat[env_grid, geom_grid]
    env.steadybot_dsl_geom_quat_origins = quat_origins
    for index, binding in getattr(env, "steadybot_motion_bindings", {}).items():
        geom_id = geom_ids[index]
        pose = torch.cat((origins[ids,index] + env.scene.env_origins[ids], quat_origins[ids,index]), 1)
        if not hasattr(env, "steadybot_motion_target_speed"):
            env.steadybot_motion_target_speed = torch.zeros((env.num_envs,len(geom_ids)),device=env.device)
        env.steadybot_motion_target_speed[ids,index] = 0
        write_motion_target(env.sim.data, binding, ids, pose, reset=True)
        model.geom_pos[ids,geom_id] = 0
        model.geom_quat[ids,geom_id] = pose.new_tensor([1,0,0,0])

    motion_count = sum(
        1 for scenario in scenarios for obj in scenario.get("topology", [])
        if obj.get("motion") is not None
    )
    motion_width = max(1, motion_count)
    motion_start = getattr(env, "steadybot_motion_start_step", None)
    if motion_start is None or motion_start.shape[1] != motion_width:
        motion_start = torch.full(
            (env.num_envs, motion_width), -1, device=env.device, dtype=torch.long
        )
    motion_start[ids] = -1
    env.steadybot_motion_start_step = motion_start
    event_slots = max(len(sc["phases"]) for sc in scenarios) * 16
    if not hasattr(env, "steadybot_event_fired"):
        env.steadybot_event_fired = torch.zeros((env.num_envs, event_slots), device=env.device, dtype=torch.bool)
    if not hasattr(env, "steadybot_event_trigger_s"):
        env.steadybot_event_trigger_s = torch.full((env.num_envs, event_slots), float("inf"), device=env.device)
    env.steadybot_event_fired[ids] = False
    env.steadybot_event_trigger_s[ids] = float("inf")
    for selected_ids, scenario in zip(subsets, scenarios, strict=True):
        if not any(phase.get("events") for phase in scenario["phases"]):
            continue
        selected_counters = counters[selected_ids]
        for phase_index, phase in enumerate(scenario["phases"]):
            for event_index, event in enumerate(phase.get("events", [])):
                slot = phase_index * 16 + event_index
                env.steadybot_event_trigger_s[selected_ids, slot] = _sample_batch(
                    env, selected_ids, selected_counters, 900 + slot,
                    event.get("at_s", 0.0),
                )
    counter_count = sum(len(scenario.get("counters", [])) for scenario in scenarios)
    width = max(1, counter_count)
    values = getattr(env, "steadybot_ppo_counter_values", None)
    previous = getattr(env, "steadybot_ppo_counter_active", None)
    fired = getattr(env, "steadybot_ppo_counter_fired", None)
    last_trigger = getattr(env, "steadybot_ppo_counter_last_trigger_step", None)
    active_steps = getattr(env, "steadybot_ppo_counter_active_steps", None)
    trigger_count = getattr(env, "steadybot_ppo_counter_trigger_count", None)
    if values is None or values.shape[1] != width:
        values = torch.zeros((env.num_envs, width), device=env.device)
        previous = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.bool)
        fired = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.bool)
        last_trigger = torch.full((env.num_envs, width), -10**9, device=env.device, dtype=torch.long)
        active_steps = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.long)
        trigger_count = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.long)
    elif last_trigger is None or last_trigger.shape[1] != width:
        last_trigger = torch.full((env.num_envs, width), -10**9, device=env.device, dtype=torch.long)
        active_steps = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.long)
        trigger_count = torch.zeros((env.num_envs, width), device=env.device, dtype=torch.long)
    for slot, _scenario_id, counter in _counter_layout(program_document):
        if counter.get("reset", "episode") != "never":
            values[ids, slot] = 0.0
            fired[ids, slot] = False
            trigger_count[ids, slot] = 0
        previous[ids, slot] = False
        last_trigger[ids, slot] = -10**9
        active_steps[ids, slot] = 0
    env.steadybot_ppo_counter_values = values
    env.steadybot_ppo_counter_active = previous
    env.steadybot_ppo_counter_fired = fired
    env.steadybot_ppo_counter_last_trigger_step = last_trigger
    env.steadybot_ppo_counter_active_steps = active_steps
    env.steadybot_ppo_counter_trigger_count = trigger_count
    cached_reward = getattr(env, "steadybot_counter_step_reward", None)
    if cached_reward is not None:
        cached_reward[ids] = 0.0


def _sample_motion_vector(env, ids, counters, salt: int, value: Any) -> torch.Tensor:
    return torch.stack([
        _sample_batch(env, ids, counters, salt + axis, component)
        for axis, component in enumerate(value)
    ], dim=1)


def _waypoint_offsets(
    elapsed: torch.Tensor, points: torch.Tensor, speed: torch.Tensor, loop: str
) -> torch.Tensor:
    """Evaluate a constant-speed piecewise-linear path without integration drift."""
    if points.ndim == 2:
        points = points.unsqueeze(0)
    origin = torch.zeros_like(points[:, :1])
    points = torch.cat((origin, points), dim=1)
    if loop == "loop":
        points = torch.cat((points, origin), dim=1)
    segment = points[:, 1:] - points[:, :-1]
    lengths = torch.linalg.vector_norm(segment, dim=2).clamp(min=1.0e-6)
    cumulative = torch.cumsum(lengths, dim=1)
    total = cumulative[:, -1]
    distance = elapsed * speed
    if loop == "loop":
        distance = torch.remainder(distance, total)
    elif loop == "ping_pong":
        cycle = torch.remainder(distance, 2.0 * total)
        distance = torch.where(cycle <= total, cycle, 2.0 * total - cycle)
    else:
        distance = torch.clamp(distance, max=total)
    index = torch.sum(distance.unsqueeze(1) >= cumulative, dim=1).clamp(max=lengths.shape[1] - 1)
    gather_scalar = index.unsqueeze(1)
    previous_index = (index - 1).clamp(min=0).unsqueeze(1)
    previous = torch.where(
        index > 0, torch.gather(cumulative, 1, previous_index).squeeze(1),
        torch.zeros_like(distance),
    )
    chosen_length = torch.gather(lengths, 1, gather_scalar).squeeze(1)
    gather_vector = index[:, None, None].expand(-1, 1, 3)
    chosen_start = torch.gather(points[:, :-1], 1, gather_vector).squeeze(1)
    chosen_segment = torch.gather(segment, 1, gather_vector).squeeze(1)
    fraction = ((distance - previous) / chosen_length).clamp(0.0, 1.0)
    return chosen_start + fraction.unsqueeze(1) * chosen_segment


@requires_model_fields("geom_pos", "geom_quat")
def update_scenario_motion(
    env,
    env_ids: torch.Tensor | None,
    program_document: dict[str, Any],
) -> None:
    """Move DSL geometry along smooth deterministic kinematic trajectories."""
    if not any(obj.get("motion") for sc in program_document["scenarios"] for obj in sc.get("topology", ())):
        return
    if not hasattr(env, "steadybot_dsl_geom_origins"):
        return
    ids = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(env.device, dtype=torch.long)
    )
    model = env.sim.model
    geom_ids = env.steadybot_dsl_geom_ids
    cursor = 0
    motion_slot = 0
    for scenario_id, scenario in enumerate(_runtime_scenarios(program_document)):
        scenario_mask = env.steadybot_scenario_ids[ids] == scenario_id
        for obj in scenario.get("topology", []):
            repeat = 16 if obj["type"] == "rough_grid" else 1
            motion = obj.get("motion")
            if motion is not None:
                selected = ids[scenario_mask]
                if selected.numel():
                    episode_counters = getattr(
                        env, "steadybot_episode_counters",
                        torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
                    )
                    counters = episode_counters[selected]
                    delay = _sample_batch(
                        env, selected, counters, 1100 + motion_slot * 32,
                        motion.get("start_delay_s", 0.0),
                    )
                    episode_elapsed = env.episode_length_buf[selected].float() * float(env.step_dt)
                    ready = episode_elapsed >= delay
                    if "activation" in motion:
                        ready &= scenario_condition(env, motion["activation"])[selected]
                        starts = getattr(env, "steadybot_motion_start_step", None)
                        if starts is None:
                            starts = torch.full(
                                (env.num_envs, motion_slot + 1), -1,
                                device=env.device, dtype=torch.long,
                            )
                            env.steadybot_motion_start_step = starts
                        start = starts[selected, motion_slot]
                        new_start = (start < 0) & ready
                        start = torch.where(new_start, env.episode_length_buf[selected], start)
                        starts[selected, motion_slot] = start
                        active = start >= 0
                        motion_elapsed = torch.clamp(
                            (env.episode_length_buf[selected] - start).float() * float(env.step_dt),
                            min=0.0,
                        )
                    else:
                        active = ready
                        motion_elapsed = torch.clamp(episode_elapsed - delay, min=0.0)
                    axis = _sample_motion_vector(
                        env, selected, counters, 1101 + motion_slot * 32,
                        motion.get("axis", [1, 0, 0]),
                    )
                    axis /= torch.linalg.vector_norm(axis, dim=1, keepdim=True).clamp(min=1.0e-6)
                    operator = motion["operator"]
                    offset = torch.zeros((selected.numel(), 3), device=env.device)
                    rotation_delta = None
                    if operator == "oscillate":
                        amplitude = _sample_batch(
                            env, selected, counters, 1104 + motion_slot * 32,
                            motion.get("amplitude", 0.0),
                        )
                        period = _sample_batch(
                            env, selected, counters, 1105 + motion_slot * 32,
                            motion.get("period_s", 1.0),
                        ).clamp(min=1.0e-6)
                        phase = torch.deg2rad(_sample_batch(
                            env, selected, counters, 1106 + motion_slot * 32,
                            motion.get("phase_deg", 0.0),
                        ))
                        wave = amplitude * torch.sin(2.0 * math.pi * motion_elapsed / period + phase)
                        offset = wave.unsqueeze(1) * axis
                    elif operator == "linear":
                        speed = _sample_batch(
                            env, selected, counters, 1104 + motion_slot * 32,
                            motion.get("speed", 0.1),
                        )
                        offset = (speed * motion_elapsed).unsqueeze(1) * axis
                    elif operator == "waypoints":
                        speed = _sample_batch(
                            env, selected, counters, 1104 + motion_slot * 32,
                            motion.get("speed", 0.1),
                        )
                        # Waypoint distributions are sampled independently per world.
                        sampled = torch.stack([
                            _sample_motion_vector(
                                env, selected, counters,
                                1110 + motion_slot * 128 + point_index * 3, point,
                            )
                            for point_index, point in enumerate(motion["points"])
                        ], dim=1)
                        offset = _waypoint_offsets(
                            motion_elapsed, sampled, speed, motion.get("loop", "ping_pong")
                        )
                    elif operator == "rotate":
                        angular_speed = torch.deg2rad(_sample_batch(
                            env, selected, counters, 1104 + motion_slot * 32,
                            motion.get("angular_speed_deg_s", 30.0),
                        ))
                        half_angle = 0.5 * angular_speed * motion_elapsed
                        rotation_delta = torch.cat(
                            (torch.cos(half_angle).unsqueeze(1), axis * torch.sin(half_angle).unsqueeze(1)),
                            dim=1,
                        )
                    offset = torch.where(active.unsqueeze(1), offset, torch.zeros_like(offset))
                    for local_index in range(cursor, cursor + repeat):
                        binding = getattr(env, "steadybot_motion_bindings", {}).get(local_index)
                        if binding is not None:
                            from .moving_objects import write_motion_target
                            position = env.steadybot_dsl_geom_origins[selected, local_index] + offset
                            rotation = env.steadybot_dsl_geom_quat_origins[selected, local_index]
                            if rotation_delta is not None:
                                rotation = torch.where(active[:,None], quat_mul(rotation, rotation_delta), rotation)
                            pose = torch.cat((position + env.scene.env_origins[selected], rotation), 1)
                            previous = env.sim.data.mocap_pos[selected, binding.mocap_id]
                            env.steadybot_motion_target_speed[selected,local_index] = (
                                torch.linalg.vector_norm(pose[:,:3]-previous, dim=1) / env.step_dt
                            )
                            write_motion_target(env.sim.data, binding, selected, pose)
                            continue
                        model.geom_pos[selected, geom_ids[local_index]] = (
                            env.steadybot_dsl_geom_origins[selected, local_index] + offset
                        )
                        if rotation_delta is not None:
                            rotated = quat_mul(
                                env.steadybot_dsl_geom_quat_origins[selected, local_index],
                                rotation_delta,
                            )
                            model.geom_quat[selected, geom_ids[local_index]] = torch.where(
                                active.unsqueeze(1), rotated,
                                env.steadybot_dsl_geom_quat_origins[selected, local_index],
                            )
                motion_slot += 1
            cursor += repeat


@requires_model_fields("jnt_range")
def reset_scenario_spawn(env, env_ids, program_document: dict[str, Any], asset_cfg=SceneEntityCfg("robot")) -> None:
    ids = (torch.arange(env.num_envs, device=env.device, dtype=torch.long)
           if env_ids is None else env_ids.to(env.device, dtype=torch.long))
    asset = env.scene[asset_cfg.name]
    defaults = asset.data.default_root_state[ids]
    pose = defaults.new_zeros((ids.numel(), 6))
    velocity = torch.zeros_like(pose)
    subset_scenarios = env.steadybot_scenario_ids[ids]
    scenarios = _runtime_scenarios(program_document)
    floors = []
    samples = {}
    for sid, scenario in enumerate(scenarios):
        rows = (torch.arange(ids.numel(), device=ids.device) if len(scenarios) == 1
                else (subset_scenarios == sid).nonzero().flatten())
        if not rows.numel():
            continue
        selected = ids[rows]
        spawn = scenario.get("spawn", {})
        for field, dst, start, salt in (
            ("position", pose, 0, 700), ("rotation_deg", pose, 3, 710),
            ("linear_velocity", velocity, 0, 720), ("angular_velocity", velocity, 3, 730),
        ):
            for axis, value in enumerate(spawn.get(field, ())):
                if isinstance(value, (int, float)):
                    if value != 0:
                        dst[rows, start+axis] = value
                else:
                    key = (salt + axis, distribution_bounds(value))
                    if key not in samples:
                        samples[key] = _sample_batch(env, ids, env.steadybot_episode_counters[ids], salt + axis, value)
                    dst[rows, start+axis] = samples[key][rows]
        floor = spawn.get("ground_on")
        if floor is not None:
            geom = env._steadybot_reset_topology[3][f"dsl_{scenario['id']}_{floor}"]
            top = env.sim.model.geom_pos[selected, geom, 2] + env.sim.model.geom_size[selected, geom, 2]
            floors.append((rows, torch.zeros_like(top) if ("terrain_seed" in program_document or "universal" in program_document.get("jump",{})) else top))
    positions = defaults[:, :3] + pose[:, :3] + env.scene.env_origins[ids]
    angles = torch.deg2rad(pose[:, 3:])
    orientations = quat_mul(defaults[:, 3:7], quat_from_euler_xyz(*angles.unbind(-1)))
    universal = program_document.get("jump", {}).get("universal", {})
    map_start = universal.get("map_spawn") and not getattr(env, "wheel_benchmark", False)
    # Fixed world assignments must exist before selecting the first terrain.
    if "jump" in program_document and not hasattr(env, "jump"):
        from .jump import Jump
        env.jump = Jump(env, program_document["jump"])
    if map_start:
        from .map_spawn import spawn_map
        spawn_map(env, ids, positions, orientations, universal)
        if "ditch" in universal:
            env.jump.ditch.spawn(env, ids, positions, orientations)
    elif floors:
        from .grounded_spawn import WheelKinematics
        if not hasattr(env, "steadybot_wheel_kinematics"):
            env.steadybot_wheel_kinematics = WheelKinematics(env.sim.mj_model, env.device)
        rows = torch.cat([row for row, _ in floors])
        tops = torch.cat([top for _, top in floors])
        worlds = ids[rows]
        lowest = env.steadybot_wheel_kinematics.lowest_point(env.sim.data.qpos, worlds, orientations[rows])
        positions[rows, 2] = env.scene.env_origins[worlds, 2] + tops - lowest + pose[rows, 2]
    if not map_start and ("terrain_seed" in program_document or "universal" in program_document.get("jump",{})):
        from .terrain import spawn
        spawn(env, ids, positions)
    asset.write_root_link_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=ids)
    asset.write_root_link_velocity_to_sim(defaults[:, 7:13] + velocity, env_ids=ids)
    if not hasattr(env, "steadybot_episode_start_root_pos"):
        env.steadybot_episode_start_root_pos = torch.zeros((env.num_envs, 3), device=env.device)
    env.steadybot_episode_start_root_pos[ids] = positions
    if program_document.get("id") == "follow-point-v1":
        from .follow_point import Pursuit
        if not hasattr(env, "pursuit"):
            env.pursuit = Pursuit(env, program_document.get("pursuit_limits"), program_document.get("pursuit_recovery"), program_document.get("target_spawn_radius_m"), program_document.get("stationary_target"))
            if "group_weights" in program_document:
                from .pursuit_stages import PursuitStages
                env.pursuit.stages = PursuitStages(env, program_document["group_weights"], program_document.get("leg_posture"), program_document.get("vary_early_routes", False), program_document.get("adaptive_reach_rewards", False), far_speed_reward_boost=program_document.get("far_speed_reward_boost", 0.))
        env.pursuit.reset(env, ids, positions, orientations)
    if "jump" in program_document:
        env.jump.reset(env, ids, orientations)
        if env.jump.get_up:
            from .get_up import spawn
            spawn(env, asset, ids, positions, orientations, defaults[:, 7:13] + velocity)
    reset_traveled_distance(env, ids, positions)


def reset_traveled_distance(env, ids, positions):
    if not hasattr(env, "steadybot_traveled_distance"):
        env.steadybot_traveled_distance = torch.zeros(env.num_envs, device=env.device)
        env.steadybot_distance_previous_xy = torch.zeros((env.num_envs, 2), device=env.device)
    env.steadybot_traveled_distance[ids] = 0.0
    env.steadybot_distance_previous_xy[ids] = positions[:, :2]


def update_traveled_distance(env):
    """Accumulate planar path length, once per simulator step, excluding resets."""
    if not hasattr(env, "steadybot_traveled_distance"):
        return
    step = env.common_step_counter
    if getattr(env, "steadybot_distance_update_step", None) == step:
        return
    xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    delta = torch.linalg.vector_norm(xy - env.steadybot_distance_previous_xy, dim=1)
    env.steadybot_traveled_distance += torch.nan_to_num(delta, nan=0.0, posinf=0.0)
    env.steadybot_distance_previous_xy.copy_(xy)
    env.steadybot_distance_update_step = step


def reset_standing_time(env, ids) -> None:
    if hasattr(env, "steadybot_standing_steps"):
        env.steadybot_standing_steps[ids] = 0
        env.steadybot_standing_record[ids] = 0


def scenario_condition(
    env, condition: dict[str, Any], *, elapsed_override: torch.Tensor | None = None
) -> torch.Tensor:
    op = condition["operator"]
    if op in {"all", "any", "not"}:
        values = [
            scenario_condition(env, child, elapsed_override=elapsed_override)
            for child in condition["conditions"]
        ]
        stacked = torch.stack(values)
        if op == "all":
            return torch.all(stacked, dim=0)
        if op == "any":
            return torch.any(stacked, dim=0)
        return ~stacked[0]
    if op == "course_complete":
        return env.steadybot_course_complete
    if op == "timer":
        timer = (
            env.episode_length_buf.float() * env.step_dt
            if elapsed_override is None else elapsed_override
        )
        return timer >= float(condition.get("value", 0.0))
    robot = env.scene["robot"]
    if op == "upright":
        attitude = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
        return attitude <= float(condition.get("max", 0.15))
    if op == "fallen":
        attitude = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
        return attitude >= float(condition.get("max", math.radians(65)))
    if op == "counter":
        value = scenario_counter_value(env, str(condition["counter"]))
    elif op == "height":
        value = robot.data.root_link_pos_w[:, 2]
    elif op == "support_height":
        from .mdp import support_height
        value = support_height(env)
    elif op == "speed":
        value = torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1)
    elif op == "attitude":
        value = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
    elif op == "contact":
        value = contact_count(
            env,
            tuple(condition.get("robot_parts", ())),
            tuple(condition.get("objects", ())),
        )
    elif op == "zone" or op == "position":
        return _inside_condition_region(env, condition)
    elif op == "distance_traveled":
        update_traveled_distance(env)
        value = env.steadybot_traveled_distance
    elif op == "airborne":
        support_contacts = contact_count(env, (".*(?:wheel|foot).*",), ())
        return support_contacts < 1.0
    elif op == "landing":
        support_contacts = contact_count(env, (".*(?:wheel|foot).*",), ())
        return (support_contacts >= 1.0) & (torch.abs(robot.data.root_link_lin_vel_w[:, 2]) < 0.25)
    elif op == "jump_progress":
        value = robot.data.root_link_lin_vel_w[:, 2]
    else:
        raise RuntimeError(f"unsupported validated condition operator {op}")
    result = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    if "min" in condition:
        result &= value >= float(condition["min"])
    if "max" in condition:
        result &= value <= float(condition["max"])
    if "value" in condition:
        result &= value >= float(condition["value"])
    elif op == "contact" and "min" not in condition and "max" not in condition:
        result &= value >= 1.0
    return result


def _inside_condition_region(env, condition: dict[str, Any]) -> torch.Tensor:
    """Check the base against a literal region or scenario-object AABB."""
    robot_position = env.scene["robot"].data.root_link_pos_w
    origins = getattr(env.scene, "env_origins", None)
    local_position = robot_position if origins is None else robot_position - origins
    if condition.get("objects"):
        patterns = tuple(
            rf"dsl_.*_{re.escape(name)}(?:_\d+)?" for name in condition["objects"]
        )
        geom_ids = _matching_geom_ids(env, "task_objects", patterns)
        if getattr(env, "steadybot_motion_bindings", None):
            centers = env.sim.data.geom_xpos[:, geom_ids]
            local_position = robot_position
        else:
            centers = env.sim.model.geom_pos[:, geom_ids]
        half_sizes = env.sim.model.geom_size[:, geom_ids]
        inside = torch.all(
            torch.abs(local_position.unsqueeze(1) - centers) <= half_sizes,
            dim=2,
        )
        return torch.any(inside, dim=1)
    center = torch.tensor(
        [float(distribution_bounds(x)[1]) for x in condition.get("center", [0, 0, 0])],
        device=env.device,
    )
    if "easy_center" in condition:
        easy = center.new_tensor([distribution_bounds(v)[1] for v in condition["easy_center"]])
        center = easy + (center-easy)*env.steadybot_episode_difficulty[:, None]
    delta = local_position - center
    if "radius" in condition:
        radius = float(distribution_bounds(condition["radius"])[1])
        return torch.linalg.vector_norm(delta, dim=1) <= radius
    size = torch.tensor(
        [float(distribution_bounds(x)[1]) for x in condition.get("size", [0.1, 0.1, 0.1])],
        device=env.device,
    )
    return torch.all(torch.abs(delta) <= 0.5 * size, dim=1)


def _matching_geom_ids(env, entity_name: str, patterns: tuple[str, ...]) -> torch.Tensor:
    if entity_name == "task_objects" and getattr(env, "steadybot_geom_name_map", None):
        ids = set()
        for pattern in patterns or (".*",):
            matches = [i for name, i in env.steadybot_geom_name_map.items() if re.fullmatch(pattern, name)]
            if not matches:
                raise ValueError(f"No scenario geometry matching {pattern!r}")
            ids.update(matches)
        return torch.tensor(sorted(ids), device=env.device, dtype=torch.long)
    entity = env.scene[entity_name]
    if not patterns:
        return entity.indexing.geom_ids.to(device=env.device, dtype=torch.long)
    cache = getattr(env, "steadybot_contact_geom_cache", {})
    key = (entity_name, patterns)
    if key in cache:
        return cache[key]
    expressions = tuple(
        pattern if any(ch in pattern for ch in ".*+?[]{}()|^$")
        else f"^{re.escape(pattern)}$"
        for pattern in patterns
    )
    selected_chunks: list[torch.Tensor] = []
    for expression in expressions:
        matched = False
        try:
            local_geom_ids, _ = entity.find_geoms((expression,))
        except ValueError:
            local_geom_ids = []
        if len(local_geom_ids):
            selected_chunks.append(
                entity.indexing.geom_ids[local_geom_ids].to(
                    device=env.device, dtype=torch.long
                )
            )
            matched = True
        if entity_name == "robot":
            try:
                local_body_ids, _ = entity.find_bodies((expression,))
            except ValueError:
                local_body_ids = []
            if len(local_body_ids):
                body_ids = entity.indexing.body_ids[local_body_ids].to(
                    device=env.device, dtype=torch.long
                )
                geom_body = env.sim.model.geom_bodyid
                selected_chunks.append(torch.nonzero(
                    torch.isin(geom_body, body_ids), as_tuple=False
                ).flatten().to(dtype=torch.long))
                matched = True
        if not matched:
            raise ValueError(
                f"contact filter {expression!r} matched no geom or body in {entity_name!r}"
            )
    selected = torch.unique(torch.cat(selected_chunks))
    cache[key] = selected
    env.steadybot_contact_geom_cache = cache
    return selected


def active_contacts(env):
    """Warp reuses capacity beyond the live global contact count."""
    data = env.sim.data
    contact = data.contact
    valid = (contact.geom[:, 0] >= 0) & (contact.geom[:, 1] >= 0)
    if getattr(contact, "dim", None) is not None:
        valid &= contact.dim > 0
    count = getattr(data, "nacon", None)
    if count is not None:
        slots = getattr(env, "_contact_slots", None)
        if slots is None or slots.shape != valid.shape or slots.device != valid.device:
            slots = torch.arange(len(valid), device=valid.device, dtype=torch.int32)
            env._contact_slots = slots
        valid &= slots < count[:1]
    return valid


def contact_count(
    env,
    robot_parts: tuple[str, ...] = (),
    objects: tuple[str, ...] = (),
) -> torch.Tensor:
    """Count contacts per world, optionally filtering both sides by safe names."""
    contact = env.sim.data.contact
    world_ids = contact.worldid.long()
    geom_pair = contact.geom.long()
    valid = active_contacts(env) & (world_ids >= 0) & (world_ids < env.num_envs)
    if robot_parts or objects:
        robot_ids = _matching_geom_ids(env, "robot", robot_parts)
        valid &= torch.isin(geom_pair[:, 0], robot_ids) | torch.isin(geom_pair[:, 1], robot_ids)
    if objects:
        object_patterns = tuple(
            rf"dsl_.*_{re.escape(name)}(?:_\d+)?" for name in objects
        )
        object_ids = _matching_geom_ids(env, "task_objects", object_patterns)
        valid &= torch.isin(geom_pair[:, 0], object_ids) | torch.isin(geom_pair[:, 1], object_ids)
    result = torch.zeros(env.num_envs, device=env.device)
    # Keep this branchless: a host-side bool() would synchronize CUDA every PPO step.
    safe_world_ids = world_ids.clamp(min=0, max=env.num_envs - 1)
    result.scatter_add_(0, safe_world_ids, valid.to(dtype=result.dtype))
    return result


def _counter_layout(program_document: dict[str, Any]):
    slot = 0
    for scenario_id, scenario in enumerate(_runtime_scenarios(program_document)):
        for counter in scenario.get("counters", []):
            yield slot, scenario_id, counter
            slot += 1


def scenario_counter_value(env, name: str, program_document: dict[str, Any] | None = None) -> torch.Tensor:
    result = torch.zeros(env.num_envs, device=env.device)
    document = program_document or getattr(env, "steadybot_scenario_program", None)
    if document is None:
        return result
    for slot, scenario_id, counter in _counter_layout(document):
        if counter["id"] == name:
            result = torch.where(
                env.steadybot_scenario_ids == scenario_id,
                env.steadybot_ppo_counter_values[:, slot],
                result,
            )
    return result


def update_scenario_counters(env, program_document: dict[str, Any]) -> torch.Tensor:
    """Update named counters once per reward step and return their PPO score."""
    step = getattr(env, "common_step_counter", None)
    if step is not None and getattr(env, "steadybot_counter_update_step", None) == step:
        return env.steadybot_counter_step_reward
    env.steadybot_scenario_program = program_document
    reward = torch.zeros(env.num_envs, device=env.device)
    for slot, scenario_id, counter in _counter_layout(program_document):
        raw_active = (
            (env.steadybot_scenario_ids == scenario_id)
            & scenario_condition(env, counter["when"])
        )
        active_steps = getattr(env, "steadybot_ppo_counter_active_steps", None)
        if active_steps is None:
            active_steps = torch.zeros_like(env.steadybot_ppo_counter_values, dtype=torch.long)
            env.steadybot_ppo_counter_active_steps = active_steps
        active_steps[:, slot] = torch.where(
            raw_active, active_steps[:, slot] + 1, torch.zeros_like(active_steps[:, slot])
        )
        debounce_steps = max(1, math.ceil(float(counter.get("debounce_s", 0.0)) / float(getattr(env, "step_dt", 1.0))))
        active = raw_active & (active_steps[:, slot] >= debounce_steps)
        mode = counter.get("mode", "rising_edge")
        if mode == "per_step":
            triggered = active
        elif mode == "once":
            triggered = active & ~env.steadybot_ppo_counter_fired[:, slot]
        elif mode == "falling_edge":
            triggered = ~active & env.steadybot_ppo_counter_active[:, slot]
        else:
            triggered = active & ~env.steadybot_ppo_counter_active[:, slot]
        last_trigger = getattr(env, "steadybot_ppo_counter_last_trigger_step", None)
        if last_trigger is None:
            last_trigger = torch.full_like(env.steadybot_ppo_counter_values, -10**9, dtype=torch.long)
            env.steadybot_ppo_counter_last_trigger_step = last_trigger
        cooldown_steps = math.ceil(float(counter.get("cooldown_s", 0.0)) / float(getattr(env, "step_dt", 1.0)))
        now = getattr(
            env, "episode_length_buf",
            torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        )
        triggered &= (now - last_trigger[:, slot]) >= cooldown_steps
        trigger_count = getattr(env, "steadybot_ppo_counter_trigger_count", None)
        if trigger_count is None:
            trigger_count = torch.zeros_like(env.steadybot_ppo_counter_values, dtype=torch.long)
            env.steadybot_ppo_counter_trigger_count = trigger_count
        if "max_triggers" in counter:
            triggered &= trigger_count[:, slot] < int(counter["max_triggers"])
        increment = float(counter.get("increment", 1.0))
        current = env.steadybot_ppo_counter_values[:, slot]
        aggregation = counter.get("aggregation", "sum")
        if aggregation == "count":
            updated = current + 1.0
        elif aggregation == "last":
            updated = torch.full_like(current, increment)
        elif aggregation == "min":
            candidate = torch.full_like(current, increment)
            updated = torch.where(
                trigger_count[:, slot] == 0, candidate, torch.minimum(current, candidate)
            )
        elif aggregation == "max":
            candidate = torch.full_like(current, increment)
            updated = torch.where(
                trigger_count[:, slot] == 0, candidate, torch.maximum(current, candidate)
            )
        else:
            updated = current + increment
        env.steadybot_ppo_counter_values[:, slot] = torch.where(triggered, updated, current)
        if "maximum" in counter:
            env.steadybot_ppo_counter_values[:, slot].clamp_(max=float(counter["maximum"]))
        reward += triggered.float() * float(counter.get("reward", 0.0))
        last_trigger[:, slot] = torch.where(triggered, now, last_trigger[:, slot])
        trigger_count[:, slot] += triggered.long()
        env.steadybot_ppo_counter_active[:, slot] = active
        env.steadybot_ppo_counter_fired[:, slot] |= triggered
    if step is not None:
        env.steadybot_counter_update_step = step
        env.steadybot_counter_step_reward = reward
    return reward


def reset_phase_counters(env, world_ids: torch.Tensor, program_document: dict[str, Any]) -> None:
    """Apply explicit phase reset policies when a command phase advances."""
    for slot, scenario_id, counter in _counter_layout(program_document):
        if counter.get("reset", "episode") != "phase":
            continue
        selected = world_ids[env.steadybot_scenario_ids[world_ids] == scenario_id]
        if not selected.numel():
            continue
        env.steadybot_ppo_counter_values[selected, slot] = 0.0
        env.steadybot_ppo_counter_active[selected, slot] = False
        env.steadybot_ppo_counter_fired[selected, slot] = False
        env.steadybot_ppo_counter_active_steps[selected, slot] = 0
        env.steadybot_ppo_counter_last_trigger_step[selected, slot] = -10**9
        env.steadybot_ppo_counter_trigger_count[selected, slot] = 0


def scenario_termination(env, program_document: dict[str, Any]) -> torch.Tensor:
    if hasattr(env, "jump"):
        return env.jump.update(env)
    if hasattr(env, "pursuit"):
        path = env.pursuit
        time = path.refresh(env)
        if path.stationary:
            fallen = scenario_condition(env, {"operator": "fallen"})
            path.fallen = (time >= 1.5) & fallen
            success = path.stages.update(env, path, time) & ~fallen
            env.steadybot_course_complete.copy_(success)
            return success | path.fallen | (time >= path.end_time)
        path.time_close += (path.distance <= .20).float() * env.step_dt
        finished = time >= path.end_time
        fallen = scenario_condition(env, {"operator": "fallen"})
        path.fallen = (time >= 1.5) & fallen
        env.steadybot_course_complete.copy_(finished & ~path.fallen & (path.time_close >= .7*time) & (path.distance <= .20))
        if hasattr(path, "stages"):
            env.steadybot_course_complete.copy_(finished & ~path.fallen & path.stages.update(env,path,time))
        return finished | path.fallen
    update_traveled_distance(env)
    # Terminations run before RewardManager. Consume this frame's events here;
    # the reward callback reads the cached score without firing events twice.
    update_scenario_counters(env, program_document)
    result = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for index, scenario in enumerate(_runtime_scenarios(program_document)):
        mask = env.steadybot_scenario_ids == index
        result |= mask & scenario_condition(env, scenario["termination"])
    return result


def phase_timeout(env, program_document: dict) -> torch.Tensor:
    elapsed = (env.episode_length_buf - env.steadybot_phase_start_step) * env.step_dt
    expired = torch.zeros_like(env.steadybot_course_complete)
    for sid, scenario in enumerate(program_document["scenarios"]):
        for index, phase in enumerate(scenario["phases"]):
            if "timeout_s" in phase:
                expired |= ((env.steadybot_scenario_ids == sid) & (env.steadybot_phase_index == index)
                            & (elapsed > phase["timeout_s"]) & ~env.steadybot_course_complete)
    return expired


def scenario_success(env, program_document: dict[str, Any]) -> torch.Tensor:
    if hasattr(env, "jump"):
        return env.jump.success.float()
    result = torch.zeros(env.num_envs, device=env.device)
    for index, scenario in enumerate(_runtime_scenarios(program_document)):
        result = torch.where(
            env.steadybot_scenario_ids == index,
            scenario_condition(env, scenario["success"]).float(),
            result,
        )
    if program_document.get("family") in {"stand", "drive"}:
        from .mdp import SUPPORT_MIN_M, support_height
        result *= (support_height(env) >= SUPPORT_MIN_M).float()
    return result
