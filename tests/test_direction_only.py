from pathlib import Path
from types import SimpleNamespace
import torch
import pytest
import mjlab.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program


@pytest.mark.parametrize("mode", ["stand", "reach_point", "reach_point_split"])
def test_direction_is_only_target_input(mode):
    stand = mode == "stand"
    task = f"Mjlab-{'Stand' if stand else 'FollowPoint'}-Flat-SteadyBot"
    cfg = load_env_cfg(task)
    apply_scenario_program(cfg, load_scenario_program(Path(f"modes/{mode}/scenario.json")))
    overlay = "stand/training_128" if stand else "reach_point/training"
    apply_overlay(cfg, load_rl_cfg(task), load_overlay(Path(f"modes/{overlay}.json")))
    for name in ("actor", "critic"):
        terms = cfg.observations[name].terms
        assert set(terms) == {"gyro", "accelerometer", "projected_gravity", "joint_position",
                              "joint_velocity", "active_joint_mask", "previous_applied_action",
                              "encoder_forward_speed", "previous_requested_action", "travel_direction_xyz"} | ({"privileged_state"} if name == "critic" else set())
        term = terms["travel_direction_xyz"]
        env = SimpleNamespace(num_envs=1, device="cpu")
        assert term.func(env, **term.params).eq(0).all()
        env.scene = {"robot": SimpleNamespace(data=SimpleNamespace(heading_w=torch.tensor([torch.pi/2])))}
        env.pursuit = SimpleNamespace(error=torch.tensor([[4., 0.]]), distance=torch.tensor([4.]),
                                      stationary={"radius_m": .1})
        expected = torch.tensor([[0., -1., 0.]])
        for distance in (4., 8.):
            env.pursuit.distance.fill_(distance)
            env.pursuit.error[:, 0] = distance
            env.pursuit.velocity = torch.full((1, 2), distance)
            torch.testing.assert_close(term.func(env, **term.params), expected)
        env.pursuit.distance.fill_(.09)
        assert term.func(env, **term.params).eq(0).all()
