"""Scenario-pool allocation: total environments are independent native worlds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PoolAllocation:
    scenario: str
    environments: int
    weight: float


@dataclass(frozen=True)
class TrainingPoolSet:
    pools: tuple[Any, ...]
    allocations: tuple[PoolAllocation, ...]

    @property
    def num_envs(self) -> int:
        return sum(pool.native_world_count for pool in self.pools)

    @property
    def observation_size(self) -> int:
        return self.pools[0].observation_size

    @property
    def action_size(self) -> int:
        return self.pools[0].action_size

    @property
    def privileged_size(self) -> int:
        return self.pools[0].privileged_size


def allocate_scenario_pools(scenarios: tuple[str, ...], total: int,
                            weights: dict[str, float] | None = None) -> tuple[PoolAllocation, ...]:
    if total < len(scenarios):
        raise ValueError(
            f"num_envs={total} cannot provide one independent world for each "
            f"of {len(scenarios)} scenarios"
        )
    chosen = {name: float((weights or {}).get(name, 1.0)) for name in scenarios}
    if any(value <= 0 or not math.isfinite(value) for value in chosen.values()):
        raise ValueError("scenario weights must be finite and positive")
    remaining = total-len(scenarios)
    weight_sum = sum(chosen.values())
    exact = {name: remaining*chosen[name]/weight_sum for name in scenarios}
    counts = {name: 1+int(math.floor(exact[name])) for name in scenarios}
    leftovers = total-sum(counts.values())
    order = sorted(scenarios, key=lambda name: (exact[name]-math.floor(exact[name]), name),
                   reverse=True)
    for name in order[:leftovers]:
        counts[name] += 1
    result = tuple(PoolAllocation(name, counts[name], chosen[name]) for name in scenarios)
    if sum(item.environments for item in result) != total:
        raise AssertionError("pool allocation lost environments")
    return result


def build_training_pools(*, model_xml: str | Path, config,
                         num_envs: int) -> TrainingPoolSet:
    """Build separate native MJX-Warp pools; never merge task topologies."""

    from steadybot.training.mjx_environment import SteadyBotMjxEnvironment
    allocations = allocate_scenario_pools(
        config.scenarios, num_envs, config.scenario_weights
    )
    pools = tuple(SteadyBotMjxEnvironment(
        model_xml, skill=config.skill, scenario=item.scenario,
        num_envs=item.environments, reward_weights=config.rewards,
        randomization=config.randomization,
        episode_seconds=config.physics.episode_seconds,
        action_repeat=config.physics.action_repeat,
        solver_iterations=config.physics.solver_iterations,
        linesearch_iterations=config.physics.linesearch_iterations,
    ) for item in allocations)
    result = TrainingPoolSet(pools, allocations)
    if result.num_envs != num_envs:
        raise AssertionError("native world count differs from requested num_envs")
    return result


def audit_pool_isolation(pool_set: TrainingPoolSet, *, seed: int = 123) -> dict:
    """Execute a real per-world reset audit; raises on any neighboring mutation."""

    import jax
    import jax.numpy as jnp
    import numpy as np

    checked = 0
    for pool_index, pool in enumerate(pool_set.pools):
        count = pool.native_world_count
        # Native model fields must have an nworld axis, never a coordinate-grid clone.
        if int(pool.mx.geom_pos.shape[0]) != count:
            raise RuntimeError(f"{pool.scenario}: geom_pos has no native nworld axis")
        first = pool.reset(jax.random.split(jax.random.PRNGKey(seed+pool_index), count))
        if np.max(np.abs(np.asarray(first.data.qpos)[:, :2])) > 1.0:
            raise RuntimeError(f"{pool.scenario}: spatial offsets are being used for isolation")
        if count < 2:
            continue
        replacement = pool.reset(jax.random.split(
            jax.random.PRNGKey(seed+1000+pool_index), count))
        done = jnp.arange(count) == 0
        merged = pool.where(done, replacement, first)
        np.testing.assert_array_equal(np.asarray(merged.data.qpos)[1:],
                                      np.asarray(first.data.qpos)[1:])
        np.testing.assert_array_equal(np.asarray(merged.data.qvel)[1:],
                                      np.asarray(first.data.qvel)[1:])
        np.testing.assert_array_equal(np.asarray(merged.data.ctrl)[1:],
                                      np.asarray(first.data.ctrl)[1:])
        np.testing.assert_array_equal(np.asarray(merged.model_variant)[1:],
                                      np.asarray(first.model_variant)[1:])
        np.testing.assert_array_equal(np.asarray(merged.scene_parameters)[1:],
                                      np.asarray(first.scene_parameters)[1:])
        np.testing.assert_array_equal(np.asarray(merged.rng)[1:], np.asarray(first.rng)[1:])
        np.testing.assert_array_equal(np.asarray(merged.episode_id)[1:],
                                      np.asarray(first.episode_id)[1:])
        checked += count-1
    return {"pools": len(pool_set.pools), "worlds": pool_set.num_envs,
            "unchanged_neighbors_checked": checked}
