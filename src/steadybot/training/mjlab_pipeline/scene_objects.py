"""Fixed-topology task objects with per-world MuJoCo-Warp parameters."""

from __future__ import annotations

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .world_rng import uniform_batch


ROUGH_CELL_NAMES = tuple(f"rough_{index:02d}" for index in range(16))
TASK_GEOM_NAMES = ("floor", "obstacle", "ramp", "platform") + ROUGH_CELL_NAMES


def get_task_objects_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_string(
        """
        <mujoco model="steadybot_task_objects">
          <default><geom type="box" friction="1.0 0.004 0.0001"
            solref="0.008 1" solimp="0.92 0.98 0.002"/></default>
          <worldbody><body name="task_objects" mocap="true" pos="0 0 0">
            <geom name="floor" pos="0 0 -0.05" size="5 5 0.05" rgba="0.24 0.27 0.30 1"/>
            <geom name="obstacle" pos="0 0 -10" size="0.01 0.01 0.01" rgba="0.65 0.32 0.20 1"/>
            <geom name="ramp" pos="0 0 -10" size="0.01 0.01 0.01" rgba="0.92 0.58 0.12 1"/>
            <geom name="platform" pos="0 0 -10" size="0.01 0.01 0.01" rgba="0.35 0.45 0.55 1"/>
            %s
          </body></worldbody>
        </mujoco>
        """
        % "\n".join(
            f'<geom name="{name}" pos="0 0 -10" size="0.01 0.01 0.01" rgba="0.45 0.45 0.48 1"/>'
            for name in ROUGH_CELL_NAMES
        )
    )
    return spec


def get_task_objects_cfg() -> EntityCfg:
    return EntityCfg(spec_fn=get_task_objects_spec)


@requires_model_fields(
    "geom_pos", "geom_quat", "geom_size", "geom_friction", "geom_rbound", "geom_aabb"
)
def randomize_task_objects(
    env,
    env_ids: torch.Tensor | None,
    scenario_names: tuple[str, ...],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("task_objects", geom_names=TASK_GEOM_NAMES),
) -> None:
    """Randomize task geometry independently for exactly the reset worlds."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.long)
    entity = env.scene[asset_cfg.name]
    geom_ids = entity.indexing.geom_ids[asset_cfg.geom_ids].to(dtype=torch.long)
    model = env.sim.model
    n = len(env_ids)
    env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")

    # Restore from a known inactive state on every reset. Randomization therefore
    # never accumulates and does not touch any neighbouring world row.
    model.geom_pos[env_grid, geom_grid] = torch.tensor(
        [0.0, 0.0, -10.0], device=env.device
    )
    model.geom_size[env_grid, geom_grid] = 0.01
    model.geom_quat[env_grid, geom_grid] = torch.tensor(
        [1.0, 0.0, 0.0, 0.0], device=env.device
    )
    model.geom_friction[env_grid, geom_grid, 0] = 1.0

    counters = getattr(env, "steadybot_episode_counters", None)
    if counters is None:
        counters = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    counters[env_ids] += 1
    env.steadybot_episode_counters = counters
    draws = uniform_batch(
        env, env_ids, counters[env_ids], 0, 0.0, float(len(scenario_names))
    )
    scenario_ids = draws.to(torch.long).clamp_(max=len(scenario_names) - 1)
    params = torch.zeros((env.num_envs, 8), device=env.device)
    previous = getattr(env, "steadybot_task_parameters", None)
    if previous is not None:
        params.copy_(previous)
    params[env_ids, 0] = scenario_ids.float()
    difficulty = float(getattr(env, "steadybot_curriculum_level", 1.0))

    floor_id, obstacle_id, ramp_id, platform_id = geom_ids[:4]
    rough_ids = geom_ids[4:]
    # The floor is a per-world field too.  Advanced indexing below updates only
    # reset rows, with no Python iteration over environments.
    model.geom_pos[env_ids, floor_id] = torch.tensor([0.0, 0.0, -0.05], device=env.device)
    model.geom_size[env_ids, floor_id] = torch.tensor([5.0, 5.0, 0.05], device=env.device)

    for scenario_index, scenario in enumerate(scenario_names):
        selected = env_ids[scenario_ids == scenario_index]
        if selected.numel() == 0:
            continue
        selected_counters = counters[selected]
        if scenario == "single_wheel_obstacle":
            height = uniform_batch(
                env, selected, selected_counters, 1, 0.015, 0.025 + 0.075 * difficulty
            )
            side = torch.where(
                uniform_batch(env, selected, selected_counters, 2, 0.0, 1.0) < 0.5,
                -torch.ones_like(height), torch.ones_like(height),
            )
            x = uniform_batch(env, selected, selected_counters, 3, 0.55, 1.15)
            model.geom_pos[selected, obstacle_id] = torch.stack(
                (x, side * 0.132, height * 0.5), dim=1
            )
            model.geom_size[selected, obstacle_id] = torch.stack(
                (torch.full_like(height, 0.08), torch.full_like(height, 0.11), height * 0.5),
                dim=1,
            )
            params[selected, 1:4] = torch.stack((height, side, x), dim=1)
        elif scenario in {"ramp", "slope", "jump_drive"}:
            angle = uniform_batch(
                env, selected, selected_counters, 4, 0.04, 0.04 + 0.21 * difficulty
            )
            length = uniform_batch(env, selected, selected_counters, 5, 0.7, 1.3)
            zeros = torch.zeros_like(angle)
            model.geom_pos[selected, ramp_id] = torch.stack(
                (torch.full_like(angle, 0.9), zeros, 0.5 * length * torch.sin(angle)), dim=1
            )
            model.geom_size[selected, ramp_id] = torch.stack(
                (length * 0.5, torch.full_like(angle, 0.38), torch.full_like(angle, 0.025)), dim=1
            )
            model.geom_quat[selected, ramp_id] = torch.stack(
                (torch.cos(angle * 0.5), zeros, -torch.sin(angle * 0.5), zeros), dim=1
            )
            params[selected, 1:3] = torch.stack((angle, length), dim=1)
        elif scenario == "edge_landing":
            height = uniform_batch(
                env, selected, selected_counters, 6, 0.06, 0.06 + 0.29 * difficulty
            )
            model.geom_pos[selected, floor_id, 2] = -height - 0.05
            model.geom_pos[selected, platform_id] = torch.tensor(
                [-0.48, 0.0, -0.025], device=env.device
            )
            model.geom_size[selected, platform_id] = torch.tensor(
                [0.72, 0.55, 0.025], device=env.device
            )
            params[selected, 1] = height
        elif scenario == "rough_terrain":
            mean_height = torch.zeros(selected.numel(), device=env.device)
            for cell, geom_id in enumerate(rough_ids):
                row, col = divmod(cell, 4)
                height = uniform_batch(
                    env, selected, selected_counters, 20 + cell,
                    0.003, 0.003 + 0.052 * difficulty,
                )
                model.geom_pos[selected, geom_id] = torch.stack(
                    (
                        torch.full_like(height, 0.35 + row * 0.24),
                        torch.full_like(height, (col - 1.5) * 0.20),
                        height * 0.5,
                    ), dim=1,
                )
                model.geom_size[selected, geom_id] = torch.stack(
                    (
                        torch.full_like(height, 0.115),
                        torch.full_like(height, 0.095),
                        height * 0.5,
                    ), dim=1,
                )
                mean_height += height * 0.5 / len(rough_ids)
            params[selected, 1] = mean_height

    # All slots are boxes, so update collision bounds consistently.
    size = model.geom_size[env_grid, geom_grid]
    model.geom_rbound[env_grid, geom_grid] = torch.linalg.vector_norm(size, dim=-1)
    model.geom_aabb[env_grid, geom_grid, 0] = 0.0
    model.geom_aabb[env_grid, geom_grid, 1] = size
    env.steadybot_task_parameters = params


def task_parameters(env) -> torch.Tensor:
    params = getattr(env, "steadybot_task_parameters", None)
    return params if params is not None else torch.zeros((env.num_envs, 8), device=env.device)
