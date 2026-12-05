"""Per-world spawn/reset events with independent counter-based RNG streams."""

from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .world_rng import uniform_batch


def _ids(env, env_ids):
    return (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(env.device, dtype=torch.long)
    )


def reset_root_state_per_world(
    env, env_ids, pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] | None = None,
    fallen_orientations: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    env_ids = _ids(env, env_ids)
    asset = env.scene[asset_cfg.name]
    defaults = asset.data.default_root_state[env_ids].clone()
    pose = torch.zeros((len(env_ids), 6), device=env.device)
    velocity = torch.zeros_like(pose)
    pose_keys = ("x", "y", "z", "roll", "pitch", "yaw")
    velocity_range = velocity_range or {}
    counters = getattr(env, "steadybot_episode_counters", None)
    selected_counters = (
        counters[env_ids] if counters is not None else torch.zeros_like(env_ids)
    ) + 1
    for axis, key in enumerate(pose_keys):
        pose[:, axis] = uniform_batch(
            env, env_ids, selected_counters, 300 + axis,
            *pose_range.get(key, (0.0, 0.0)),
        )
        velocity[:, axis] = uniform_batch(
            env, env_ids, selected_counters, 310 + axis,
            *velocity_range.get(key, (0.0, 0.0)),
        )
    if fallen_orientations:
        category = torch.floor(
            uniform_batch(env, env_ids, selected_counters, 330, 0.0, 4.0)
        ).clamp_(max=3).long()
        orientations = torch.tensor(
            ((math.pi / 2, 0.0), (-math.pi / 2, 0.0),
             (0.0, math.pi / 2), (0.0, -math.pi / 2)),
            device=env.device,
        )
        pose[:, 3:5] = orientations[category]
        pose[:, 3] += uniform_batch(env, env_ids, selected_counters, 331, -0.15, 0.15)
        pose[:, 4] += uniform_batch(env, env_ids, selected_counters, 332, -0.15, 0.15)
    positions = defaults[:, :3] + pose[:, :3] + env.scene.env_origins[env_ids]
    delta = quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
    orientations = quat_mul(defaults[:, 3:7], delta)
    asset.write_root_link_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(defaults[:, 7:13] + velocity, env_ids=env_ids)


def reset_joints_per_world(
    env, env_ids, position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    env_ids = _ids(env, env_ids)
    asset = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, list):
        joint_ids = torch.tensor(joint_ids, device=env.device)
    positions = asset.data.default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
    velocities = asset.data.default_joint_vel[env_ids][:, asset_cfg.joint_ids].clone()
    counters = getattr(env, "steadybot_episode_counters", None)
    selected_counters = (
        counters[env_ids] if counters is not None else torch.zeros_like(env_ids)
    ) + 1
    positions += uniform_batch(
        env, env_ids, selected_counters, 320, *position_range,
        shape=(positions.shape[1],),
    )
    velocities += uniform_batch(
        env, env_ids, selected_counters, 321, *velocity_range,
        shape=(velocities.shape[1],),
    )
    limits = asset.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    positions.clamp_(limits[..., 0], limits[..., 1])
    asset.write_joint_state_to_sim(positions, velocities, env_ids=env_ids, joint_ids=joint_ids)
