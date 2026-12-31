"""Reset-aware PPO for the single-IMU paw and wheel policies."""

import math

import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from .ppo_returns import SteadyBotPPO
from .precision import configure_precision
from .universal_model import BodyIMUUniversal
from .velocity import DEFAULTS, Rollout


class WalkImitation:
    """Supervise the standalone policy on its own trajectories, never the mixed action."""

    metric_names = ("imitation_loss", "hip_imitation", "knee_imitation", "roll_imitation")

    def __init__(self, env, steps, cfg):
        self.env = env
        self.coefficient = cfg["coefficient"]
        self.multiplier = cfg["minimal_multiplier"]
        if not (0 <= self.coefficient < math.inf and 0 < self.multiplier < math.inf):
            raise ValueError("Invalid Walk imitation weights")
        self.targets = torch.zeros(steps, env.num_envs, 7, device=env.device)

    def before_step(self, t, obs):
        # compose() generates the teacher for this exact step during env.step().
        pass

    @torch.no_grad()
    def after_step(self, t, dones, valid):
        env = self.env
        # Terminal observations already belong to a new episode. Exclude both
        # those rows and invalid transitions, even if a teacher value was NaN.
        use = valid.reshape(-1) & ~dones.reshape(-1).bool() & (env.command_used[:, 0] > 0)
        use = use & torch.isfinite(env.teacher).all(dim=1)
        self.targets[t, :, :6].copy_(torch.where(use[:, None], env.teacher, 0.))
        # Save changing weights with the rollout so captured replay graphs
        # see the fade too. A small-assist world still learns the full gait.
        weight = env.assistance if env.cfg["residual"]["enabled"] else 0.
        self.targets[t, :, 6].copy_(torch.where(env.minimal, self.multiplier, 1.) * weight * use)

    def policy_loss(self, mean, demo):
        # Both operands use normalized actuator coordinates. PPO still uses
        # the log probability of the original unsquashed Gaussian sample.
        target = demo.detach().reshape(-1, 7)
        mse = (mean.float().reshape(-1, 6).tanh() - target[:, :6]).square().view(-1, 2, 3).mean(1)
        weight = target[:, 6]
        active = (weight > 0).float()
        count = active.sum().clamp_min(1.)
        loss = self.coefficient * (mse.mean(1) * weight).sum() / count
        per_joint = (mse * active[:, None]).sum(0) / count
        return torch.cat((loss[None], per_joint))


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
    imitation = cfg.get("residual", {}).get("imitation")
    if outputs == 6 and imitation:
        algo.imitation = WalkImitation(env, cfg["steps"], imitation)
    return algo
