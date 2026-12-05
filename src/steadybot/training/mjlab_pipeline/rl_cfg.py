"""rsl_rl PPO configuration for compact Raspberry Pi policies."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .registry import SteadyBotTaskDefinition


def make_steadybot_ppo_cfg(task: SteadyBotTaskDefinition) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(128, 128),
            activation="tanh",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.7,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(128, 128), activation="tanh", obs_normalization=True
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="steadybot.training.mjlab_pipeline.ppo_returns:SteadyBotPPO",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=task.experiment_name,
        logger="tensorboard",
        upload_model=False,
        # SteadyBotTorqueAction applies tanh itself so the trained physics path and
        # exported ONNX graph are exactly the same.
        clip_actions=None,
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=10_000,
    )
