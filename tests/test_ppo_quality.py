import torch
import pytest
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from steadybot.training.mjlab_pipeline.ppo_returns import SteadyBotPPO
from steadybot.training.mjlab_pipeline.transformer import RecurrentTransformer


def test_compact_state_only_restores_first_segment_of_each_world():
    obs = TensorDict({"sensors": torch.zeros(4, 5)}, batch_size=[4])
    groups = {"actor": ["sensors"], "critic": ["sensors"]}
    actor = RecurrentTransformer(obs, groups, "actor", 2, hidden_dims=[8],
                                 distribution_cfg={"class_name": "GaussianDistribution", "init_std": .3})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    storage = RolloutStorage("rl", 4, 3, obs, [2])
    algo = SteadyBotPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2)
    algo.enable_compact_rollout()
    storage.distribution_params = (torch.zeros_like(storage.actions),)
    storage.dones.zero_()
    storage.dones[0, 0] = 1
    storage.dones[1, 3] = 1
    algo.initial_context = torch.arange(1., 5.).reshape(1, 4, 1)
    batches = list(storage.recurrent_mini_batch_generator(2, 2))
    for batch, expected in zip(batches, [[1., 0., 2.], [3., 4., 0.]] * 2, strict=True):
        assert batch.hidden_states[0].flatten().tolist() == expected


def experiment(bad_reward, *, all_invalid=False, bad_observation=False):
    torch.manual_seed(7)
    obs = TensorDict({"sensors": torch.randn(4, 5)}, batch_size=[4])
    groups = {"actor": ["sensors"], "critic": ["sensors"]}
    actor = RecurrentTransformer(obs, groups, "actor", 2, hidden_dims=[8],
                                 distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8], obs_normalization=True)
    storage = RolloutStorage("rl", 4, 3, obs, [2])
    algo = SteadyBotPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2)
    with torch.inference_mode():
        for step in range(3):
            algo.act(obs)
            reward = torch.ones(4)
            terminal = torch.zeros(4, dtype=torch.bool)
            timeout = torch.zeros_like(terminal)
            invalid = torch.full_like(terminal, all_invalid)
            if step == 1:
                invalid[0] = True
                reward[0] = bad_reward
                terminal[:3] = True
                timeout[2] = True
                value = algo.transition.values[2, 0].item()
            next_obs = obs.clone()
            if step == 1 and bad_observation:
                next_obs["sensors"][0, 0] = float("nan")
            algo.process_env_step(next_obs, reward, terminal, {
                "invalid_physics": invalid, "time_outs": timeout,
                "standing_record_s": torch.tensor([4., 0., 2., 8.]),
                "episode_duration_s": torch.tensor([1., 1., 30., 2.]),
                "physical_fall": torch.tensor([True, True, False, False]),
            })
        algo.compute_returns(obs)
        if not all_invalid:
            assert algo.valid_transitions[1, :, 0].tolist() == [False, True, True, True]
            assert storage.returns[1, 1, 0].item() == pytest.approx(1)
            assert storage.returns[1, 2, 0].item() == pytest.approx(1 + algo.gamma * value)
            assert not storage.dones[-1, 3, 0]
            assert storage.returns[0, 0, 0].item() == pytest.approx(1)
    results = algo.update()
    assert results["excluded_transitions"] == (12 if all_invalid else 1)
    if not all_invalid:
        assert results["standing_record_mean_s"] == 1
        assert results["standing_one_second_fraction"] == 0.5
        assert results["early_fall_fraction"] == 0.5
    return torch.cat([p.detach().flatten() for model in (actor, critic) for p in model.parameters()])


def test_invalid_reward_cannot_change_recurrent_update():
    assert torch.equal(experiment(12345.), experiment(float("nan"), bad_observation=True))


def test_entirely_invalid_batch_is_skipped():
    assert torch.isfinite(experiment(float("nan"), all_invalid=True)).all()
