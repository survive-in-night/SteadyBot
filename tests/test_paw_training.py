import numpy as np
import pytest
import torch

from steadybot.training.mjlab_pipeline.paw_env import (
    END_REASONS, REWARD_NAMES, PawEnv, curriculum, pad_geometry, pad_slip, profile, rocking_cost,
)


def test_stand_transition_and_speed_cap():
    cfg = profile()["curriculum"]
    assert curriculum(cfg, 150) == ("Stand", 0.0)
    assert curriculum(cfg, 151) == ("Walk", .1)
    assert .1 < curriculum(cfg, 1700)[1] < .8
    assert curriculum(cfg, 3500)[1] == pytest.approx(.8)
    assert curriculum(cfg, 10000)[1] == pytest.approx(.8)


def _environment():
    torch.manual_seed(42)
    cfg = profile()
    cfg.update(num_envs=2)
    cfg["sensors"] = dict.fromkeys(cfg["sensors"], 0.)
    return PawEnv(cfg, "cpu")


def test_paw_observations_and_control():
    env = _environment()
    env.radar_draw.fill_(1)
    env.cfg["sensors"]["radar_off_episodes"] = 1.
    env.radar_draw[1] = 0.
    zero = torch.zeros(2, 6)
    for _ in range(50):
        obs, rewards, done, extras = env.step(zero)
        assert not done.any() and not extras["invalid_physics"].any()
    assert obs["actor"].shape == (2, 30) and obs["critic"].shape == (2, 42)
    assert env.contacts.all() and (rewards > 0).all()
    assert (env.qpos[:, 2] - .2).abs().max() < .005
    assert (obs["actor"][:, 2] - 9.81).abs().max() < .5
    assert torch.equal(obs["actor"][:, :6], env.data.sensordata[:, env.imu])
    assert obs["actor"][0, 26] == 1 and not obs["actor"][1, 24:27].any()
    assert torch.equal(obs["actor"][:, 6:24:3], env.qpos[:, env.q_ids][:, [0, 3, 1, 4, 2, 5]])
    assert torch.equal(obs["actor"][:, 7:24:3], env.qvel[:, env.v_ids][:, [0, 3, 1, 4, 2, 5]])
    assert not obs["actor"][:, 27:29].any()
    env.set_iteration(3500)
    env.walk_draw[:] = torch.tensor([.999, 0.])
    raw = torch.ones_like(zero)
    obs, *_ = env.step(raw)
    assert obs["actor"][0, 27] > 0 and obs["actor"][1, 27] == 0
    assert not env.applied_action.any()
    obs, *_ = env.step(zero)
    assert torch.equal(env.applied_action, raw.tanh())
    assert (env.ctrl.abs() <= env.limit).all()
    assert ((env.ctrl * env.qvel[:, env.v_ids]).abs() <= env.power + 1).all()


def test_timeout_resets_only_the_finished_robot():
    env = _environment()
    env.age[0] = env.episode_steps - 1
    raw = torch.full((2, 6), .25)
    obs, reward, done, extras = env.step(raw)
    assert done.tolist() == extras["time_outs"].tolist() == [True, False]
    assert env.age.tolist() == [0, 1]
    assert not obs["actor"][0, 8:24:3].any()
    assert torch.equal(env.previous[1], raw[1].tanh())
    assert reward[0] > 0 and env.score[0] == 0
    assert env.episode.tolist() == [2, 1]
    assert END_REASONS[int(env.last_end[0, 0])] == "Time limit"
    assert env.last_end[0, 2] == reward[0]
    assert not env.totals[0].any()
    env.step(torch.zeros_like(raw))
    assert not env.applied_action[0].any()
    assert torch.equal(env.applied_action[1], raw[1].tanh())


def test_fall_is_terminal_and_not_a_timeout():
    env = _environment()
    env.qpos[0, 3:7] = torch.tensor([.7071068, 0., .7071068, 0.])
    env.qpos[0, 2] = .45
    _, reward, done, extras = env.step(torch.zeros(2, 6))
    assert done.tolist() == [True, False]
    assert not extras["time_outs"].any()
    assert reward[0] == -env.cfg["rewards"]["fall"]
    assert env.age[0] == 0


def test_heading_follows_robot_and_ignores_vertical_velocity():
    env = _environment()
    env.qpos[0, 3:7] = torch.tensor([.7071068, 0., 0., .7071068])
    env.qvel[0, :3] = torch.tensor([0., .6, .9])
    env._state()
    assert torch.allclose(env.horizontal[0], torch.tensor([.6, 0.]), atol=1e-6)


def test_tilted_pad_lowest_edge_and_stationary_pivot():
    half = torch.tensor([.011, .009, .0035])
    c, s = torch.tensor(.35).cos(), torch.tensor(.35).sin()
    axes = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    centre = torch.tensor([0., 0., half[0] * s + half[2] * c])
    gap, local = pad_geometry(centre, axes, half)
    assert gap.item() == pytest.approx(0., abs=1e-8)
    previous_xy = (centre + axes @ local - local)[:2]
    slip = pad_slip(centre, axes, local, previous_xy, torch.eye(3)[:2], .02)
    assert slip.item() == pytest.approx(0., abs=1e-6)


def test_residual_applies_only_to_walking_and_preserves_ppo_sample():
    env = _environment()
    env.set_iteration(275)
    env.age.fill_(40)
    env.command[1, 0] = .10
    raw = torch.full((2, 6), .2)
    before = raw.clone()
    combined = env.compose(raw)
    assert torch.equal(raw, before)
    assert env.assist.tolist() == [0., 1.]
    assert not env.reference[0].any() and env.reference[1].abs().sum() > .1
    torch.testing.assert_close(combined[0], raw[0].tanh())
    torch.testing.assert_close(combined[1], env.reference[1] + .25 * raw[1].tanh())
    obs, *_ = env.step(raw)
    torch.testing.assert_close(obs["actor"][:, 8:24:3], combined[:, [0, 3, 1, 4, 2, 5]])
    env.cfg["residual"]["enabled"] = False
    torch.testing.assert_close(env.compose(raw), raw.tanh())


def test_oscillation_penalty_and_rocking_are_separate_and_rewards_sum():
    env = _environment()
    c = env.cfg["rewards"]
    action = torch.full((2, 6), .12)
    index = REWARD_NAMES.index("Oscillation")
    for i, raw in enumerate((action, -action, action)):
        _, reward, done, _ = env.step(raw)
        assert not done.any()
        torch.testing.assert_close(reward, env.reward_parts.sum(1))
        torch.testing.assert_close(env.score, env.totals.sum(1))
        if i < 2:
            assert not env.reward_parts[:, index].any()
    expected = -env.step_dt * c["oscillation"] * 6 * (4 * action[0, 0].tanh()).square()
    torch.testing.assert_close(env.reward_parts[:, index], expected.expand(2))
    rates = torch.tensor([[.3, .4], [.3, .4], [2., 0.]])
    cost = rocking_cost(rates, torch.tensor([False, True, True]), c)
    assert cost[2] > cost[0] > cost[1] == 0.


def test_footfalls_and_reset_in_native_solver():
    env = _environment()
    env.set_iteration(275)
    env.walk_draw[:] = torch.tensor([.7, 0.])
    for _ in range(110):
        _, _, done, extras = env.step(torch.zeros(2, 6))
        assert not done.any()
    assert env.step_count[0] >= 3 and env.step_count[1] == 0
    assert env.qpos[0, 0] > .07
    assert extras["walk_stats"][0] == 1
    env.age[0] = env.episode_steps - 1
    env.step(torch.zeros(2, 6))
    assert env.step_count[0] == 0 and env.assist[0] == 0
    assert not env.mean_velocity[0].any()


def test_paw_frame_reports_real_commands_and_step_rewards(tmp_path):
    from steadybot.entrypoints.train_paws import Live
    from steadybot.training.mjlab_pipeline.paw_viewer import movement, reward_table

    env = _environment()
    env.set_iteration(275)
    env.walk_draw[:] = torch.tensor([.7, 0.])
    env.velocity_pair = torch.zeros(2, 6)
    for _ in range(20):
        obs, *_ = env.step(torch.full((2, 6), .06))
    live = Live(tmp_path, 8082, env)
    live.next_launch = float("inf")
    live.publish(env, obs, 275, 40, 40)
    with np.load(tmp_path / "frame.npz", allow_pickle=False) as archive:
        frame = dict(archive)
    assert "Walk" in movement(frame, 0) and "Stand" in movement(frame, 1)
    assert "Oscillation" in reward_table(frame, 0) and "Body rocking" in reward_table(frame, 0)
    np.testing.assert_allclose(frame["terms"].sum(1), frame["reward"], atol=1e-6)
    np.testing.assert_allclose(frame["totals"].sum(1), frame["score"], atol=1e-5)
    sent = (frame["reference"] * frame["assist"][:, None] +
            frame["policy"] * frame["correction"][:, None]).clip(-1, 1)
    np.testing.assert_allclose(frame["actor"][:, 8:24:3], sent[:, [0, 3, 1, 4, 2, 5]], atol=1e-6)
