import json
from pathlib import Path
from types import SimpleNamespace

import torch

from steadybot.training.mjlab_pipeline.pursuit_stages import PursuitStages


def test_pursuit_groups_rank_approach_idle_retreat_and_turn():
    weights = json.loads(Path("modes/follow_point_v2/scenario.json").read_text())[
        "group_weights"
    ]
    speed = torch.tensor([0.6, 0.0, -0.6, 0.0])
    zero = torch.zeros_like(speed)
    data = SimpleNamespace(
        heading_w=zero,
        root_link_lin_vel_b=torch.stack((speed, zero, zero), 1),
        root_link_ang_vel_b=torch.stack(
            (zero, zero, torch.tensor([0.0, 0.0, 0.0, 1.0])), 1
        ),
        projected_gravity_b=torch.stack((zero, zero, zero - 1), 1),
    )
    data.root_link_lin_vel_w = data.root_link_lin_vel_b
    actions = torch.zeros(4, 8)
    env = SimpleNamespace(
        num_envs=4,
        step_dt=0.02,
        device="cpu",
        episode_length_buf=torch.ones(4, dtype=torch.long),
        scene={"robot": SimpleNamespace(data=data)},
        action_manager=SimpleNamespace(action=actions, prev_action=actions),
    )
    stages = PursuitStages(env, weights)
    stages.stage.fill_(4)
    stages.previous_angle[-1] = torch.pi
    path = SimpleNamespace(
        error=torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [-1.0, 1.0]]),
        velocity=torch.zeros(4, 2),
        approach_speed=speed,
        command=torch.stack((torch.tensor([0.6, 0.6, 0.6, 0.0]), zero, zero), 1),
        end_time=zero + 35,
        distance=zero + 2,
    )
    for _ in range(16):
        stages.previous_angle[-1] = torch.pi
        stages.update(env, path, zero + 4)
    total = sum(stages.groups.values())
    assert total[0] > 0 > total[1] > total[2]
    assert total[3] > total[1]


def test_curriculum_promotes_after_three_windows_and_demotes():
    ids = torch.arange(2048)
    env = SimpleNamespace(
        num_envs=len(ids),
        step_dt=0.02,
        device="cpu",
        episode_length_buf=ids + 1,
        last_episode_outcome=torch.ones_like(ids),
    )
    stages = PursuitStages(env, {})
    for _ in range(2):
        stages.record(env, ids)
    assert stages.level == 1
    stages.record(env, ids)
    assert stages.level == 2
    stages.stage.fill_(2)
    env.last_episode_outcome.fill_(4)
    for _ in range(3):
        stages.record(env, ids)
    assert stages.level == 1


def test_staged_encoder_and_zero_projection_transfer():
    from unittest.mock import patch
    from steadybot.training.mjlab_pipeline import mdp
    from steadybot.training.mjlab_pipeline.transformer import PursuitEmbedding

    joints = torch.zeros(2, 8)
    joints[:, 2] = joints[:, 6] = torch.tensor([4.0, -4.0])
    with patch.object(mdp, "joint_velocities_8d", return_value=joints):
        torch.testing.assert_close(
            mdp.encoder_forward_speed(None, forward_sign=1.0).flatten(),
            torch.tensor([0.3, -0.3]),
        )
        torch.testing.assert_close(
            mdp.encoder_forward_speed(None).flatten(), torch.tensor([-0.3, 0.3])
        )
    embedding = PursuitEmbedding(53)
    x = torch.randn(4, 53)
    torch.testing.assert_close(
        embedding(torch.cat((x, torch.randn(4, 6)), 1)), embedding[1](embedding[0](x))
    )


def test_leg_posture_allows_both_directions_in_turns_and_after_external_push():
    from steadybot.training.mjlab_pipeline.pursuit_stages import leg_posture_cost

    cfg = {"neutral_deg": 2, "maneuver_deg": 8, "weight": .1}
    angles = torch.tensor([0., 2., 5., 8., -8.])
    zeros = torch.zeros_like(angles)
    torch.testing.assert_close(leg_posture_cost(angles, zeros, zeros, cfg),
                               torch.tensor([0., 0., .025, .1, .1]))
    for yaw in (-1., 1.):
        assert not leg_posture_cost(angles, zeros + yaw, zeros, cfg).any()
    assert not leg_posture_cost(angles, zeros, zeros + .6, cfg).any()
