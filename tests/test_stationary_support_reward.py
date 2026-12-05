from types import SimpleNamespace
from unittest.mock import patch
import torch
from steadybot.training.mjlab_pipeline import mdp


def test_support_reward_cannot_stay_high_while_drifting_or_inverted():
    command = torch.zeros((4, 3))
    command[3, 0] = 0.5
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_w=torch.tensor([[0.,0.,0.],[0.3,0.,0.],[0.,0.,0.],[0.,0.,0.]]),
            projected_gravity_b=torch.tensor([[0.,0.,-1.],[0.,0.,-1.],[0.,0.,1.],[0.,0.,-1.]])))},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    with patch.object(mdp, "support_height_reward", return_value=torch.ones(4)):
        values = mdp.stationary_support_reward(env)
    assert values[0] == 1
    assert 0 < values[1] < 0.03
    assert 0 < values[2] < 0.001
    assert values[3] == 0
