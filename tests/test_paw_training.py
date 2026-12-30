import pytest
import torch

from steadybot.training.mjlab_pipeline.paw_env import PawEnv, curriculum, profile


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
