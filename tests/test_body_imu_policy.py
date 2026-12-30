"""Recurrent actor contracts for torso-only inertial sensing."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from steadybot.training.mjlab_pipeline.precision import configure_precision
from steadybot.training.mjlab_pipeline.universal_model import BodyIMUUniversal, Universal, pack_body_imu


def model(size, outputs, cls=BodyIMUUniversal):
    return cls(
        TensorDict({"actor": torch.zeros(1, size)}, [1]),
        {"actor": ["actor"]}, "actor", outputs,
        hidden_dims=(128, 128), activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2},
        velocity_estimation=dict(enabled=True, hidden_dims=(64, 32),
                                 mode="auxiliary_with_actor", detach_velocity_for_actor=True),
    )


@pytest.mark.parametrize("order,widths", [
    ([0, 3, 1, 4, 2, 5], (6, 3, 3, 3, 3, 3, 3, 6)),
    ([0, 4, 1, 5, 2, 6, 3, 7], (6, 3, 3, 3, 3, 6, 6, 6)),
])
def test_body_imu_layout(order, widths):
    n = len(order)
    m = model(sum(widths), n)
    imu = torch.arange(6.).expand(2, 3, 6)
    q = torch.arange(float(n)).expand(2, 3, n)
    obs = pack_body_imu(imu, q, q + 10, q + 20, imu[..., :3], imu[..., 3:])
    torch.testing.assert_close(obs[..., :6], imu)
    torch.testing.assert_close(obs[..., -6:], imu)
    motors = obs[..., 6:-6].unflatten(-1, (n, 3))
    for channel, offset in enumerate((0, 10, 20)):
        torch.testing.assert_close(motors[..., channel], q[..., order] + offset)
    assert m.widths == widths
    tokens = m.tokenize(obs)
    assert tokens.shape == (2, 3, 8, 16)
    assert m.mlp[0].in_features == 131
    assert len({mlp[0].weight.data_ptr() for mlp in m.embedding}) == 8
    for i, (mlp, chunk) in enumerate(zip(m.embedding, (obs * m.units).split(widths, -1))):
        assert mlp[0].out_features == 32 and isinstance(mlp[1], torch.nn.SiLU)
        torch.testing.assert_close(tokens[..., i, :], mlp(chunk) + m.ids[i])


@pytest.mark.parametrize("size,outputs", [(30, 6), (36, 8)])
def test_body_imu_replays_rollout_and_learns_after_reset(size, outputs):
    torch.manual_seed(321)
    m = model(size, outputs)
    obs = torch.randn(40, 2, size)
    dones = torch.zeros(40, 2, 1, dtype=torch.bool)
    dones[14, 0] = True
    start = m.empty_state(obs, 2)
    with torch.no_grad():
        rollout = []
        for x, done in zip(obs, dones):
            rollout.append(m({"actor": x}))
            m.reset(done)
    m.replay_worlds({"actor": obs}, start, dones)
    assert m.output_mean.shape == (40, 2, outputs)
    torch.testing.assert_close(m.output_mean, torch.stack(rollout), atol=1e-5, rtol=0)
    loss = -m.get_output_log_prob(torch.randn_like(m.output_mean)).mean()
    (loss + m.velocity_prediction.square().mean()).backward()
    for module in (*m.embedding, *m.blocks, m.velocity_head, m.mlp):
        for p in module.parameters():
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_transfer_only_copies_recursive_trunk():
    legacy = model(60, 8, Universal)
    target = model(30, 6)
    with torch.no_grad():
        legacy.pool["query"].fill_(0.25)
    before = {k: v.clone() for k, v in target.named_parameters()}
    source = legacy.state_dict()
    target.load_transformer_trunk(source)
    for k, v in target.named_parameters():
        trunk = k.startswith(("blocks.", "pool.")) or k == "passes"
        torch.testing.assert_close(v, source[k] if trunk else before[k])
    with pytest.raises(ValueError, match="Incompatible"):
        target.load_transformer_trunk({"passes": source["passes"]})
    with pytest.raises(ValueError, match="30 paw"):
        model(60, 8)
    with pytest.raises(ValueError, match="commanded motor"):
        model(30, 8)


def test_body_imu_command_precision_survives_both_mlp_layers():
    m = model(30, 6)
    first, _, last = m.embedding[-1]
    with torch.no_grad():
        first.weight.copy_(torch.eye(32, 6))
        last.weight.copy_(torch.eye(16, 32))
        first.bias.zero_()
        last.bias.zero_()
    configure_precision(m, quantization="int8", fine_commands=True)
    cmd = torch.zeros(91, 6)
    cmd[:, 3] = torch.linspace(.92, 1., 91)
    out = m.embedding[-1](cmd)
    assert (out[1:, 3] > out[:-1, 3]).all()
    out.sum().backward()
    assert first.weight.grad.abs().sum() > 0 and last.weight.grad.abs().sum() > 0
    configure_precision(m, quantization="int8", fine_commands=True, export=True, precise_export=True)
    torch.testing.assert_close(m.embedding[-1](cmd), out, rtol=0, atol=1e-6)


def test_paw_ppo_velocity_and_checkpoint():
    from steadybot.training.mjlab_pipeline.paw_ppo import make_ppo

    torch.manual_seed(42)
    cfg = dict(steps=5, epochs=4, minibatches=2, lr=1.6e-5, std=.14,
               compute=dict(precision="bf16", quantization="int8", inference_backend="int8", fine_commands=True))
    env = SimpleNamespace(num_envs=4, device="cpu", step_dt=.02, body_velocity=torch.randn(4, 3))

    def observe():
        return TensorDict({"actor": torch.randn(4, 30), "critic": torch.randn(4, 42)}, [4])

    obs = observe()
    algo = make_ppo(env, obs, cfg)
    original = algo.actor.embedding[0][0].weight.detach().clone()
    with torch.inference_mode():
        for i in range(cfg["steps"]):
            assert algo.act(obs).shape == (4, 6)
            torch.testing.assert_close(env.body_velocity, algo.velocity.target[i])
            env.body_velocity = torch.randn(4, 3)
            obs = observe()
            algo.process_env_step(obs, torch.randn(4), torch.tensor([i == 2, False, False, False]), {})
        algo.compute_returns(obs)
    metrics = algo.update()
    assert metrics["optimizer_steps"] == cfg["epochs"] * cfg["minibatches"]
    assert 0 < metrics["velocity_loss"] < float("inf")
    assert not torch.equal(original, algo.actor.embedding[0][0].weight)
    clone = make_ppo(env, obs, cfg)
    assert clone.load(algo.save())
    assert clone.velocity.count == cfg["steps"] * env.num_envs
    torch.testing.assert_close(clone.velocity.scale, algo.velocity.scale)
    torch.testing.assert_close(clone.actor.state_dict(), algo.actor.state_dict())
