"""Reset-aware PPO for the single-IMU paw and wheel policies."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from .ppo_returns import SteadyBotPPO
from .precision import configure_precision
from .universal_model import BodyIMUUniversal
from .velocity import DEFAULTS, Rollout


class _BodyVelocity(Rollout):
    """Supervise the pre-action prediction without requiring a Jump Mix scene."""

    @torch.no_grad()
    def before(self, t):
        self.target[t].copy_(self.env.body_velocity)

    def after(self, t, valid, dones, extras):
        # The paw environment tracks its own balance and episode statistics.
        pass

    def prepare(self, valid):
        return {k: v for k, v in super().prepare(valid).items() if k.startswith("velocity_")}


class PawPPO(SteadyBotPPO):
    def save(self):
        return {**super().save(), "velocity_state": self.velocity.state()}

    def load(self, loaded_dict, load_cfg=None, strict=True):
        resume = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
            if "velocity_state" in loaded_dict:
                self.velocity.restore(loaded_dict["velocity_state"])
        return resume


def make_ppo(env, obs, cfg):
    """Build the RSL-RL algorithm. Collect rollouts under torch.inference_mode()."""
    batches = cfg["minibatches"]
    if batches < 1 or env.num_envs % batches:
        raise ValueError("World replay requires num_envs divisible by minibatches")
    outputs = (obs["actor"].shape[-1] - 12) // 3
    velocity = dict(DEFAULTS, enabled=True, mode="auxiliary_with_actor")
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = BodyIMUUniversal(
        obs, groups, "actor", outputs,
        hidden_dims=(128, 128), activation="tanh",
        distribution_cfg=dict(class_name="GaussianDistribution", init_std=cfg["std"], std_type="log"),
        velocity_estimation=velocity,
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(128, 128), activation="tanh",
                      obs_normalization=True)
    storage = RolloutStorage("rl", env.num_envs, cfg["steps"], obs, (outputs,), device=env.device)
    algo = PawPPO(
        actor, critic, storage, device=env.device,
        num_learning_epochs=cfg["epochs"], num_mini_batches=batches,
        clip_param=.1, gamma=.99, lam=.95, learning_rate=cfg["lr"], schedule="fixed",
        desired_kl=.01, entropy_coef=.001,
    )
    configure_precision(actor, **cfg["compute"])
    configure_precision(critic, precision=cfg["compute"]["precision"])
    actor.cache_backend = "graph"
    # Select SteadyBotPPO's reset-aware loss and keep the initial KV context
    # once per rollout. The default RSL trajectory packer cannot replay it.
    algo.staged_pursuit = True
    algo.replay_initial_context = True
    algo.enable_world_replay(capture=True)
    algo.velocity = _BodyVelocity(algo, env, velocity)
    return algo
