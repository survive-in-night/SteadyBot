import pytest
import torch

from scripts import evaluate_paw_walk as walk
from steadybot.training.mjlab_pipeline.paw_env import (
    PawEnv, next_assist, profile, scheduled_assist, speed_assist, walk_speed,
)


def test_slow_episode_mix_preserves_stand_and_fast_commands():
    c = profile()["curriculum"]
    slow = c["slow_walk"]
    draw = (torch.arange(20000) + .5) / 20000
    goals = walk_speed(draw, c["stand_fraction"], .8, slow)
    assert (goals == 0).sum() == 3000
    low = goals[(goals > 0) & (goals <= .30)]
    assert len(low) == 5950
    assert .12 <= low.min() < .121 and .299 < low.max() <= .30
    assert .799 < goals.max() <= .80
    assert (goals.diff() >= 0).all()
    assert torch.equal(walk_speed(draw, .15, .8, dict(slow, fraction=0)), walk_speed(draw, .15, .8))


def test_assist_tracks_goal_not_ramp_and_resets_with_world():
    cfg = profile()
    cfg.update(num_envs=10)
    env = PawEnv(cfg, "cpu", 2826)
    env.set_iteration(2826, assistance=.7)
    env.walk_draw[:] = torch.tensor([.99, .25, .99, .01, .20] * 2)
    raw = torch.zeros(10, 6)
    env.step(raw)
    assert env.command[1, 0] == env.command[2, 0] < .02
    _, _, _, info = env.step(raw)
    assert env.assist.tolist() == pytest.approx([.1, .1, .7, 0., .1] * 2, abs=1e-6)
    assert info["walk_stats"][17] == 4 and info["walk_stats"][21] == pytest.approx(.4)
    assert env.minimal.sum() == 2
    env._reset(torch.tensor([2]))
    assert env.target_speed[2] == env.assist[2] == 0
    assert env.target_speed[1] > 0
    assert speed_assist(torch.tensor([.12, .30, .325, .35, .50]), .7, env.slow_cfg).tolist() == pytest.approx(
        [.1, .1, .4, .7, .7], abs=1e-6)
    env.set_iteration(3000, assistance=.04)
    env.compose(raw)
    assert env.assist.max().item() == pytest.approx(.04)


def test_acceleration_is_continuous_and_guard_can_still_pause():
    gait = profile()["residual"]
    old = .8 * (9000 - 2825) / (9000 - 2025)
    assert scheduled_assist(gait, 2825) == pytest.approx(old)
    assert scheduled_assist(gait, 2800) == pytest.approx(.8 * 6200 / 6975)
    assert scheduled_assist(gait, 4500) == 0.
    assert next_assist(gait, 2825, old, .4, .44, 4.) == pytest.approx(old - old / 1675)
    assert next_assist(gait, 2825, old, .4, .44, 1.8) == old
    assert next_assist(gait, 2825, old, .1, .44, 4.) > old


def test_fixed_walk_pairing_uses_original_commands_with_new_speed_cap():
    cfg = profile()
    cfg.update(num_envs=4)
    cfg["curriculum"]["stand_fraction"] = 0.
    env = PawEnv(cfg, "cpu", 2826)
    _, initial = walk._reset(env)
    for _ in range(25):
        env.step(torch.zeros(4, 6))
    torch.testing.assert_close(env.command_used[:, 0], torch.tensor([.12, .22, .12, .22]))
    torch.testing.assert_close(env.assist, torch.full((4,), .1))
    cfg["curriculum"].pop("slow_walk")
    env.set_iteration(2826, assistance=.7)
    _, other = walk._reset(env)
    assert (initial == other).all()
    for _ in range(25):
        env.step(torch.zeros(4, 6))
    torch.testing.assert_close(env.assist, torch.full((4,), .7))
