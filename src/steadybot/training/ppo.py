"""Shared-policy PPO over separate native MJX-Warp scenario pools."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from steadybot.control.neural.policy import NumpyMlpPolicy
from steadybot.training.checkpoint import save_checkpoint, save_rollout_preview


class Transition(NamedTuple):
    observation: Any
    privileged_observation: Any
    action: Any
    old_log_probability: Any
    value: Any
    reward: Any
    done: Any
    qpos: Any
    scene_parameters: Any
    episode_id: Any
    model_variant: Any
    capacity_overflow: Any


class PpoBatch(NamedTuple):
    observation: Any
    privileged_observation: Any
    action: Any
    old_log_probability: Any
    old_value: Any
    advantage: Any
    returns: Any


@dataclass(frozen=True)
class TrainingSummary:
    updates: int
    environments: int
    mean_final_reward: float
    checkpoint: Path


def train_ppo(*, environment, ppo_config, num_envs: int, seed: int,
              output_path: str | Path, metadata: dict,
              progress_every: int = 100) -> TrainingSummary:
    try:
        import jax
        import jax.numpy as jnp
        from flax import linen as nn
        import optax
    except ImportError as exc:
        raise RuntimeError("PPO requires JAX, Flax and Optax") from exc

    pools = tuple(getattr(environment, "pools", (environment,)))
    if sum(pool.native_world_count for pool in pools) != num_envs:
        raise ValueError("num_envs must equal the sum of independent native worlds")
    obs_size, action_size = environment.observation_size, environment.action_size
    privileged_size = environment.privileged_size

    class ActorCritic(nn.Module):
        action_size: int

        @nn.compact
        def __call__(self, observation, privileged):
            actor = nn.tanh(nn.Dense(128, name="actor_dense_0")(observation))
            actor = nn.tanh(nn.Dense(128, name="actor_dense_1")(actor))
            mean = nn.Dense(self.action_size, name="actor_output")(actor)
            critic = jnp.concatenate((observation, privileged), axis=-1)
            critic = nn.tanh(nn.Dense(128, name="critic_dense_0")(critic))
            critic = nn.tanh(nn.Dense(128, name="critic_dense_1")(critic))
            value = nn.Dense(1, name="critic_output")(critic)[..., 0]
            log_std = self.param("log_std", nn.initializers.constant(-0.5),
                                 (self.action_size,))
            return mean, jnp.broadcast_to(log_std, mean.shape), value

    model = ActorCritic(action_size)
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = model.init(init_key, jnp.zeros((1, obs_size)),
                        jnp.zeros((1, privileged_size)))
    optimizer = optax.chain(optax.clip_by_global_norm(1.0),
                            optax.adam(ppo_config.learning_rate))
    optimizer_state = optimizer.init(params)

    def log_probability(mean, log_std, action):
        clipped = jnp.clip(action, -0.999999, 0.999999)
        pre = jnp.arctanh(clipped)
        gaussian = -0.5*jnp.sum(((pre-mean)/jnp.exp(log_std))**2+
                                2*log_std+jnp.log(2*jnp.pi), axis=-1)
        return gaussian-jnp.sum(jnp.log(1-clipped**2+1e-6), axis=-1)

    def make_collect(pool):
        count = pool.native_world_count
        def collect(current_params, env_state, observation, rng):
            def one(carry, _):
                state, obs, step_rng = carry
                step_rng, noise_key, reset_key = jax.random.split(step_rng, 3)
                mean, log_std, value = model.apply(
                    current_params, obs, state.privileged_observation)
                action = jnp.tanh(mean+jnp.exp(log_std)*jax.random.normal(noise_key, mean.shape))
                logp = log_probability(mean, log_std, action)
                next_state, next_obs, reward, done, info = pool.step(state, action)
                reset_state = pool.reset(jax.random.split(reset_key, count))
                next_state = pool.where(done, reset_state, next_state)
                next_obs = jnp.where(done[:, None], reset_state.observation, next_obs)
                transition = Transition(
                    obs, state.privileged_observation, action, logp, value,
                    reward, done, state.data.qpos, state.scene_parameters,
                    state.episode_id, state.model_variant,
                    info["capacity_overflow"],
                )
                return (next_state, next_obs, step_rng), transition
            return jax.lax.scan(one, (env_state, observation, rng), None,
                                length=ppo_config.rollout_steps)
        return jax.jit(collect)

    def advantages(current_params, final_observation, final_privileged, transitions):
        _, _, bootstrap = model.apply(current_params, final_observation, final_privileged)
        def reverse(carry, item):
            gae, next_value = carry
            reward, done, value = item
            alive = 1.0-done.astype(jnp.float32)
            delta = reward+ppo_config.gamma*alive*next_value-value
            gae = delta+ppo_config.gamma*ppo_config.gae_lambda*alive*gae
            return (gae, value), gae
        (_, _), result = jax.lax.scan(
            reverse, (jnp.zeros_like(bootstrap), bootstrap),
            (transitions.reward, transitions.done, transitions.value), reverse=True)
        return result, result+transitions.value

    def update(current_params, current_optimizer_state, batch):
        normalized_advantage = ((batch.advantage-jnp.mean(batch.advantage))/
                                (jnp.std(batch.advantage)+1e-8))
        def epoch(carry, _):
            epoch_params, opt_state = carry
            def loss_fn(candidate):
                mean, log_std, value = model.apply(
                    candidate, batch.observation, batch.privileged_observation)
                ratio = jnp.exp(log_probability(mean, log_std, batch.action)-
                                batch.old_log_probability)
                actor_loss = -jnp.mean(jnp.minimum(
                    ratio*normalized_advantage,
                    jnp.clip(ratio, 1-ppo_config.clip_epsilon,
                             1+ppo_config.clip_epsilon)*normalized_advantage))
                clipped_value = batch.old_value+jnp.clip(
                    value-batch.old_value, -ppo_config.clip_epsilon,
                    ppo_config.clip_epsilon)
                critic_loss = 0.5*jnp.mean(jnp.maximum(
                    (value-batch.returns)**2, (clipped_value-batch.returns)**2))
                entropy = jnp.mean(jnp.sum(
                    log_std+0.5*jnp.log(2*jnp.pi*jnp.e), axis=-1))
                return (actor_loss+ppo_config.value_coefficient*critic_loss-
                        ppo_config.entropy_coefficient*entropy)
            loss, gradients = jax.value_and_grad(loss_fn)(epoch_params)
            updates, opt_state = optimizer.update(gradients, opt_state, epoch_params)
            return (optax.apply_updates(epoch_params, updates), opt_state), loss
        return jax.lax.scan(epoch, (current_params, current_optimizer_state), None,
                            length=ppo_config.update_epochs)

    collect_functions = tuple(make_collect(pool) for pool in pools)
    advantage_jit, update_jit = jax.jit(advantages), jax.jit(update)
    key, *reset_keys = jax.random.split(key, len(pools)+1)
    states = [pool.reset(jax.random.split(reset_key, pool.native_world_count))
              for pool, reset_key in zip(pools, reset_keys)]
    observations = [state.observation for state in states]
    pool_rngs = list(jax.random.split(key, len(pools)))

    def actor_from_params(current_params):
        learned = current_params["params"]
        names = ("actor_dense_0", "actor_dense_1", "actor_output")
        return NumpyMlpPolicy(
            weights=tuple(np.asarray(learned[name]["kernel"], np.float32) for name in names),
            biases=tuple(np.asarray(learned[name]["bias"], np.float32) for name in names),
            observation_mean=np.zeros(obs_size, np.float32),
            observation_std=np.ones(obs_size, np.float32))

    output_path = Path(output_path).resolve()
    progress_path = output_path.with_suffix(".progress.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_reward = 0.0
    last_record = {"update": 0, "mean_reward": 0.0, "environments": num_envs}
    for update_index in range(1, ppo_config.max_updates+1):
        transitions_by_pool, advantages_by_pool, returns_by_pool = [], [], []
        for index, (pool, collect_fn) in enumerate(zip(pools, collect_functions)):
            pool_rngs[index], rollout_key = jax.random.split(pool_rngs[index])
            (states[index], observations[index], _), transitions = collect_fn(
                params, states[index], observations[index], rollout_key)
            adv, returns = advantage_jit(
                params, observations[index], states[index].privileged_observation,
                transitions)
            transitions_by_pool.append(transitions)
            advantages_by_pool.append(adv)
            returns_by_pool.append(returns)

        def flatten(value):
            return value.reshape((-1,)+value.shape[2:])
        batch = PpoBatch(*[
            jnp.concatenate(values, axis=0) for values in (
                [flatten(t.observation) for t in transitions_by_pool],
                [flatten(t.privileged_observation) for t in transitions_by_pool],
                [flatten(t.action) for t in transitions_by_pool],
                [flatten(t.old_log_probability) for t in transitions_by_pool],
                [flatten(t.value) for t in transitions_by_pool],
                [flatten(value) for value in advantages_by_pool],
                [flatten(value) for value in returns_by_pool],
            )])
        (params, optimizer_state), losses = update_jit(params, optimizer_state, batch)
        all_rewards = np.concatenate([np.asarray(t.reward).reshape(-1)
                                      for t in transitions_by_pool])
        if any(bool(np.asarray(t.capacity_overflow).any()) for t in transitions_by_pool):
            raise RuntimeError("MJX-Warp contact/constraint capacity overflow")
        last_reward = float(all_rewards.mean())
        if progress_every and update_index % progress_every == 0:
            print(f"update={update_index} reward={last_reward:.4f} "
                  f"loss={float(np.asarray(losses[-1])):.4f}")
        if update_index == 1 or update_index % max(1, ppo_config.checkpoint_every) == 0:
            record = {"update": update_index, "mean_reward": last_reward,
                      "loss": float(np.asarray(losses[-1])), "environments": num_envs,
                      "pools": {pool.scenario: pool.native_world_count for pool in pools}}
            last_record = record
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True)+"\n")
            save_checkpoint(output_path, actor_from_params(params),
                            {**metadata, **record, "status": "experimental"})
            qpos_parts, scene_parts, task_parts, episode_parts, variant_parts = [], [], [], [], []
            remaining = 16
            scenario_names = []
            for pool, transitions in zip(pools, transitions_by_pool):
                take = min(remaining, pool.native_world_count)
                if take <= 0:
                    break
                qpos_parts.append(np.asarray(transitions.qpos)[:, :take])
                scene_parts.append(np.asarray(transitions.scene_parameters)[:, :take])
                episode_parts.append(np.asarray(transitions.episode_id)[:, :take])
                variant_parts.append(np.asarray(transitions.model_variant)[:, :take])
                task_parts.append(np.full((ppo_config.rollout_steps, take),
                                          pool.task.task_id, np.int32))
                scenario_names.extend([pool.scenario]*take)
                remaining -= take
            save_rollout_preview(
                output_path.with_suffix(".rollout.npz"),
                np.concatenate(qpos_parts, axis=1),
                {**record, "schema_version": 2,
                 "training_environments": num_envs,
                 "preview_environments": 16-remaining,
                 "scenario_names": scenario_names},
                task_ids=np.concatenate(task_parts, axis=1),
                scene_parameters=np.concatenate(scene_parts, axis=1),
                episode_ids=np.concatenate(episode_parts, axis=1),
                model_variants=np.concatenate(variant_parts, axis=1))

    save_checkpoint(output_path, actor_from_params(params), {**metadata, **last_record})
    return TrainingSummary(ppo_config.max_updates, num_envs, last_reward, output_path)
