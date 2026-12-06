from types import SimpleNamespace

import torch

from steadybot.training.mjlab_pipeline.mdp import stand_position_error


def test_position_cost_is_local_to_spawn_and_only_for_zero_command():
    start = torch.tensor([[10., 4., 0.]]).repeat(5, 1)
    pos = start.clone()
    pos[:, 0] += torch.tensor([0.02, 0.18, 0.33, 100., 1.])
    pos[:, 2] += 3.
    command = torch.zeros(5, 3)
    command[-1, 0] = 1.
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))},
        steadybot_episode_start_root_pos=start,
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    cost = stand_position_error(env)
    assert cost[0] == cost[-1] == 0
    assert 0 < cost[1] < cost[2] < cost[3] <= 1

def test_level_chassis_prefers_level_supported_stance(monkeypatch):
    from steadybot.training.mjlab_pipeline import mdp

    angle = torch.deg2rad(torch.tensor([0., 2., 4., -4., 0., 0.]))
    gravity = torch.stack((torch.zeros_like(angle), angle.sin(), -angle.cos()), dim=1)
    command = torch.zeros(6, 3)
    command[-1, 0] = 1.
    monkeypatch.setattr(mdp, "projected_gravity", lambda env: gravity)
    monkeypatch.setattr(mdp, "motion_command", lambda env: command)
    monkeypatch.setattr(mdp, "support_height", lambda env: torch.tensor([.13, .13, .13, .13, .08, .13]))
    level, small, left, right, collapsed, moving = mdp.level_chassis_reward(None)
    assert level == 1 and level > small > left > 0
    assert left == right and collapsed == moving == 0
