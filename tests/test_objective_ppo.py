from pathlib import Path
from types import SimpleNamespace

import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from steadybot.training.mjlab_pipeline.ppo_returns import ObjectiveCritic, ObjectivePPO
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program


def test_split_scenario_changes_only_the_objective_schedule():
    base = load_scenario_program(Path("modes/follow_point_v2/scenario.json")).document
    split = load_scenario_program(Path("modes/follow_point_split/scenario.json")).document.copy()
    assert split.pop("ppo_passes") == ["balance", "balance", "tracking", "tracking"]
    groups = split.pop("ppo_objectives")
    assert set(groups["balance"]) & set(groups["tracking"]) == {"smoothness", "failure_termination"}
    assert base == split


def test_conflicting_objectives_keep_independent_returns_and_gradients():
    torch.manual_seed(7)
    obs = TensorDict({"sensors": torch.randn(4, 5)}, batch_size=[4])
    groups = {"actor": ["sensors"], "critic": ["sensors"]}
    actor = MLPModel(obs, groups, "actor", 2, hidden_dims=[8],
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": .3})
    critic = ObjectiveCritic(obs, groups, "critic", 1, hidden_dims=[8], objectives=2)
    storage = RolloutStorage("rl", 4, 2, obs, [2])
    algo = ObjectivePPO(actor, critic, storage, gamma=.9, lam=1., num_learning_epochs=4, num_mini_batches=2)
    rates = torch.tensor([[10., -10., -2.]]).repeat(4, 1)
    manager = SimpleNamespace(active_terms=["a", "b", "shared"], _step_reward=rates, _scale_by_dt=True)
    algo.configure_objectives(SimpleNamespace(reward_manager=manager, step_dt=.1),
                              {"balance":["a", "shared"], "task":["b", "shared"]},
                              ["balance", "balance", "task", "task"])
    with torch.inference_mode():
        for i in range(2):
            algo.act(obs)
            end = torch.full((4,), i == 1)
            timeout = end.clone()
            timeout[:3] = False
            invalid = end.clone()
            invalid[1:] = False
            algo.process_env_step(obs, rates.sum(1) * .1, end, {"time_outs": timeout, "invalid_physics": invalid})
        algo.compute_returns(obs)
    rewards = torch.tensor([.8, -1.2])
    torch.testing.assert_close(algo.objective_returns[1, 1], rewards)
    torch.testing.assert_close(algo.objective_returns[0, 1], 1.9 * rewards)
    torch.testing.assert_close(algo.objective_returns[0, 0], rewards)
    torch.testing.assert_close(algo.objective_returns[1, 3], rewards + .9 * algo.objective_values[1, 3])
    assert algo.objective_advantages[1, 0].isnan().all()
    updates = []
    head_weights = list(critic.mlp.parameters())[-2]
    hook = head_weights.register_hook(lambda grad: updates.append(grad.abs().sum(1).ne(0).tolist()))
    stats = algo.update()
    hook.remove()
    assert updates == [[True, False]] * 4 + [[False, True]] * 4
    assert stats["optimizer_steps_balance"] == stats["optimizer_steps_task"] == 4
    assert stats["excluded_transitions"] == 1
    assert storage.values.shape == (2, 4, 1)
