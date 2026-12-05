from types import SimpleNamespace
import torch
from steadybot.training.mjlab_pipeline.scenario_runtime import (
    reset_traveled_distance, update_traveled_distance,
)


def test_round_trip_counts_path_and_partial_reset_excludes_teleport():
    positions = torch.zeros((2, 3))
    env = SimpleNamespace(num_envs=2, device="cpu", common_step_counter=0,
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=positions))})
    reset_traveled_distance(env, torch.tensor([0, 1]), positions)
    for x in (1., 0.):
        env.common_step_counter += 1
        positions[:, 0] = x
        update_traveled_distance(env)
        update_traveled_distance(env)
    torch.testing.assert_close(env.steadybot_traveled_distance, torch.tensor([2., 2.]))
    positions[0, 0] = 100.
    reset_traveled_distance(env, torch.tensor([0]), positions[:1])
    env.common_step_counter += 1
    positions[:, 0] += 1
    update_traveled_distance(env)
    torch.testing.assert_close(env.steadybot_traveled_distance, torch.tensor([1., 3.]))
