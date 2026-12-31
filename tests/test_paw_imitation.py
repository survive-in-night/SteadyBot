import pytest
import torch

from steadybot.training.mjlab_pipeline.paw_env import PawEnv, profile
from steadybot.training.mjlab_pipeline.paw_ppo import WalkImitation, make_ppo


def _walk(n=10):
    torch.manual_seed(42)
    cfg = profile()
    cfg.update(num_envs=n, steps=8, epochs=1, minibatches=2)
    env = PawEnv(cfg, "cpu", 1750)
    env.set_iteration(1750, assistance=.9)
    env.age.fill_(40)
    env.command[:, 0] = .2
    return env


def test_cohort_mixed_across_batches_and_bounded_by_fade():
    env = _walk()
    raw = torch.full((10, 6), .25)
    sent = env.compose(raw)
    assert env.minimal.reshape(2, 5).sum(1).tolist() == [1, 1]
    assert env.assist.tolist() == pytest.approx([.1, .9, .9, .9, .9] * 2)
    assert env.correction[0] > env.correction[1]
    torch.testing.assert_close(sent, (env.reference * env.assist[:, None]
                                      + raw.tanh() * env.correction[:, None]).clamp(-1, 1))
    expected = env.teacher.clone()
    env.compose(-raw)
    torch.testing.assert_close(env.teacher, expected)
    torch.testing.assert_close(env.teacher[0], env.teacher[1])
    env.command[0, 0] = 0.
    env.set_iteration(1750, assistance=.05)
    env.compose(raw)
    assert env.assist.tolist() == pytest.approx([0.] + [.05] * 9)
    assert not env.minimal[0] and not env.teacher[0].any()
    env.set_iteration(1750, assistance=0.)
    torch.testing.assert_close(env.compose(raw), raw.tanh())
    assert env.minimal[5]
    assert not env.assist.any() and not env.teacher.any()


def test_teacher_labels_same_step_ignore_resets_stand_and_bad_data():
    env = _walk()
    guide = WalkImitation(env, 2, env.cfg["residual"]["imitation"])
    env.command[1, 0] = 0.
    env.age[2] = env.episode_steps - 1
    teacher = env.compose(torch.zeros(10, 6))
    _, _, done, extras = env.step(torch.zeros(10, 6))
    assert done[2] and env.age[2] == 0
    valid = ~extras["invalid_physics"]
    valid[3] = False
    env.teacher[4, 0] = float("nan")
    guide.after_step(0, done, valid)
    env._reset(torch.arange(10))
    assert guide.targets[0, :, 6].tolist() == pytest.approx([2.7, 0., 0., 0., 0., 2.7, .9, .9, .9, .9])
    assert not guide.targets[0, 1:5].any()
    torch.testing.assert_close(guide.targets[0, 0, :6], teacher[0] / .1)
    assert extras["walk_stats"][12].item() == 2
    assert extras["walk_stats"][15].item() == pytest.approx(.4)
    assert extras["walk_stats"][16].item() == pytest.approx(.2)


def test_loss_trains_unassisted_means_with_stronger_low_assist_gradients():
    env = _walk()
    guide = WalkImitation(env, 1, env.cfg["residual"]["imitation"])
    mean = torch.zeros(1, 3, 6, requires_grad=True)
    labels = torch.tensor([[[.5, 0., 0., -.5, 0., 0., w] for w in (3., 1., 0.)]])
    result = guide.policy_loss(mean, labels)
    assert result.tolist() == pytest.approx([.5, .25, 0., 0.])
    result[0].backward()
    assert mean.grad[0, 0, 0] < 0 and mean.grad[0, 0, 3] > 0
    torch.testing.assert_close(mean.grad[0, 0], 3 * mean.grad[0, 1])
    assert not mean.grad[0, 2].any()
    assert not guide.policy_loss(mean, torch.zeros_like(labels)).any()
    assert guide.policy_loss(labels[..., :6].atanh(), labels)[0].item() == pytest.approx(0.)


def test_ppo_replay_uses_ordinary_samples_and_reports_imitation():
    env = _walk()
    obs = env.observations()
    algo = make_ppo(env, obs, env.cfg)
    with torch.inference_mode():
        for i in range(env.cfg["steps"]):
            raw = algo.act(obs)
            obs, reward, done, extras = env.step(raw)
            algo.process_env_step(obs, reward, done, extras)
            torch.testing.assert_close(algo.storage.actions[i], raw)
        algo.compute_returns(obs)
    metrics = algo.update()
    assert metrics["optimizer_steps"] == 2
    assert all(metrics[key] > 0. for key in WalkImitation.metric_names)
