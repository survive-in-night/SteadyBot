from types import SimpleNamespace

import torch

from steadybot.training.mjlab_pipeline.scenario_runtime import (
    scenario_termination, update_scenario_counters,
)


def test_counter_termination_sees_current_event_without_double_reward_update():
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace()},
        device="cpu", num_envs=1, step_dt=0.02, common_step_counter=1,
        episode_length_buf=torch.tensor([1]), steadybot_scenario_ids=torch.tensor([0]),
        steadybot_ppo_counter_values=torch.zeros((1, 1)),
        steadybot_ppo_counter_active=torch.zeros((1, 1), dtype=torch.bool),
        steadybot_ppo_counter_fired=torch.zeros((1, 1), dtype=torch.bool),
    )
    program = {"scenarios": [{
        "counters": [{"id": "ticks", "when": {"operator": "timer", "value": 0},
                      "mode": "per_step", "reward": -3}],
        "termination": {"operator": "counter", "counter": "ticks", "min": 1},
    }]}
    assert scenario_termination(env, program).item()
    for _ in range(2):
        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([-3.]))
        assert env.steadybot_ppo_counter_values.item() == 1
    env.common_step_counter += 1
    env.episode_length_buf += 1
    assert scenario_termination(env, program).item()
    assert env.steadybot_ppo_counter_values.item() == 2
