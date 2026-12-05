import math
from types import SimpleNamespace

import pytest
import torch

from steadybot.training.mjlab_pipeline.mdp import standing_time_reward
from steadybot.training.mjlab_pipeline.scenario_runtime import reset_standing_time


def worlds(dt, scaled=True):
    gravity = torch.tensor([[0., 0., -1.], [0., 0., -1.]])
    positions = torch.zeros(2, 3, 3)
    positions[:, 0, 2] = 0.13
    robot = SimpleNamespace(
        _steadybot_support_bodies=(0, 1, 2),
        data=SimpleNamespace(projected_gravity_b=gravity, body_link_pos_w=positions),
    )
    return SimpleNamespace(scene={"robot": robot}, step_dt=dt,
                           cfg=SimpleNamespace(scale_rewards_by_dt=scaled),
                           episode_length_buf=torch.zeros(2, dtype=torch.long))


@pytest.mark.parametrize("dt", [0.02, 0.1])
@pytest.mark.parametrize("scaled", [True, False])
def test_integrated_bonus_and_decay(dt, scaled):
    env = worlds(dt, scaled)
    rewards = [standing_time_reward(env)[0].item() * (dt if scaled else 1)
               for _ in range(round(10 / dt) + 1)]
    assert sum(rewards[:-1]) == pytest.approx(10 * (1 - math.exp(-1)))
    assert rewards[-1] / rewards[0] == pytest.approx(math.exp(-1))


def test_recovery_and_independent_reset():
    env = worlds(0.1)
    first = standing_time_reward(env)
    data = env.scene["robot"].data
    data.projected_gravity_b[0, 2] = 0
    data.body_link_pos_w[1, 0, 2] = 0.08
    assert standing_time_reward(env).tolist() == [0, 0]
    data.projected_gravity_b[0, 2] = -1
    data.body_link_pos_w[1, 0, 2] = 0.13
    reset_standing_time(env, [1])
    recovered = standing_time_reward(env)
    assert recovered.tolist() == [0, first[1].item()]
    assert torch.allclose(standing_time_reward(env), first * math.exp(-0.1 / 10))
