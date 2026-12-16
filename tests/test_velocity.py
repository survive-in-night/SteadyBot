from pathlib import Path
from types import SimpleNamespace as NS
import torch
import pytest
from tensordict import TensorDict
from steadybot.training.mjlab_pipeline import velocity as v
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
from steadybot.training.mjlab_pipeline.transformer import SpatialPursuitTransformer


def profile(mode):
    return load_overlay(Path(f"modes/jump_mit/velocity_{mode}.json"))


def actor(mode, detach=True):
    torch.manual_seed(42)
    n = 64 if mode else 65
    cfg = (
        v.settings(profile(mode)) | dict(detach_velocity_for_actor=detach)
        if mode
        else None
    )
    return SpatialPursuitTransformer(
        TensorDict(dict(actor=torch.zeros(1, n)), [1]),
        {"actor": ["actor"]},
        "actor",
        8,
        hidden_dims=(128, 128),
        activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2},
        velocity_estimation=cfg,
    )


def test_profiles_and_transfer():
    a, b, c = [profile(m) for m in "abc"]
    for x in (a, b, c):
        x.pop("velocity_estimation")
    assert a == b == c
    assert sum(n for k, n in v.TERMS) == 64
    old = actor(None)
    initial = []
    for mode in "abc":
        model = actor(mode)
        model.load_state_dict(v.migrate(old.state_dict(), model))
        initial.append(model({"actor": torch.ones(2, 64)}))
        clone = actor(mode)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone({"actor": torch.ones(2, 64)}), initial[-1])
    torch.testing.assert_close(initial[0], initial[1])
    torch.testing.assert_close(initial[0], initial[2])
    with pytest.raises(ValueError):
        v.migrate(model.state_dict(), model)
    with pytest.raises(ValueError):
        v.settings({"velocity_estimation": {"enabled": True, "mode": "auxiliary"}})


@pytest.mark.parametrize("detach", [True, False])
def test_gradient(detach):
    model = actor("c", detach)
    with torch.no_grad():
        model.mlp[0].weight[:, 128:] = 0.04
    y = model({"actor": torch.randn(3, 64)})
    assert model.velocity_prediction.shape == (3, 3)
    y.sum().backward(retain_graph=True)
    head = model.velocity_head[0].weight
    assert (head.grad is None) == detach
    model.zero_grad()
    label = torch.randn(3, 3, requires_grad=True)
    v.velocity_loss(model.velocity_prediction, label, torch.ones(3)).backward()
    assert (
        label.grad is None
        and head.grad.norm() > 0
        and model.blocks[0].qkv.weight.grad.norm() > 0
    )


def test_time_and_reset():
    model = actor("b")
    obs = torch.randn(6, 2, 64)
    dones = torch.zeros(6, 2, 1, dtype=torch.bool)
    dones[2, 0] = True

    def replay(x):
        model.replay_worlds({"actor": x}, torch.zeros(32, 2, 129), dones)
        return model.velocity_prediction.clone()

    expected = replay(obs)
    online = []
    for x, end in zip(obs, dones):
        model({"actor": x})
        online.append(model.velocity_prediction)
        model.reset(end)
    torch.testing.assert_close(torch.stack(online), expected)
    obs[0] += 10
    obs[-1] += 7
    changed = replay(obs)
    torch.testing.assert_close(changed[3:5, 0], expected[3:5, 0])
    assert not torch.allclose(changed[3:5, 1], expected[3:5, 1])


def test_local_and_mask():
    from mjlab.entity.data import EntityData

    d = NS(
        root_link_quat_w=torch.tensor([[0.5**0.5, 0, 0, 0.5**0.5]] * 2),
        root_link_lin_vel_w=torch.tensor([[1.0, 0, 0], [1.0, 0, 0]]),
        heading_w=torch.zeros(2),
        projected_gravity_b=torch.tensor([[0.0, 0, -1]] * 2),
    )
    d.root_link_lin_vel_b = EntityData.root_link_lin_vel_b.fget(d)
    env = NS(
        scene={"robot": NS(data=d)},
        jump=NS(xyz=torch.zeros(2, 3)),
        episode_length_buf=torch.zeros(2),
        step_dt=0.02,
    )
    algo = NS(storage=NS(actions=torch.zeros(1, 2, 8)))
    roll = v.Rollout(algo, env, v.settings(profile("b")))
    roll.before(0)
    d.root_link_lin_vel_b.zero_()
    roll.prediction(
        0, NS(velocity_prediction=torch.tensor([[0.0, 0, 0], [100.0, 100.0, 100.0]]))
    )
    roll.after(
        0,
        torch.tensor([True, False]),
        torch.tensor([True, False]),
        {"time_outs": torch.tensor([True, False])},
    )
    report = roll.prepare(torch.tensor([[[True], [False]]]))
    assert (
        report["velocity_bias_y"] == pytest.approx(1)
        and report["falls_per_minute"] == 0
    )
    assert report["velocity_mae_x"] < 1e-6 and roll.count == 1
    other = v.Rollout(algo, env, roll.cfg)
    other.restore(roll.state())
    torch.testing.assert_close(roll.state(), other.state())


def test_sensor_contract(monkeypatch):
    from steadybot.training.mjlab_pipeline import mdp, scenario_runtime

    for name, n in [
        ("imu_gyro", 3),
        ("imu_accel", 3),
        ("joint_positions_8d", 8),
        ("joint_velocities_8d", 8),
    ]:
        monkeypatch.setattr(mdp, name, lambda env, n=n: torch.zeros(2, n))
    monkeypatch.setattr(scenario_runtime, "contact_count", lambda *a: torch.ones(2))
    term = NS(
        current_scale=torch.ones(7),
        _applied_torque=torch.ones(2, 7),
        raw_action=torch.zeros(2, 8),
    )
    # No simulation pose, body velocity, reward state or force channels exist here.
    env = NS(
        cfg=NS(observations={"actor": NS(enable_corruption=False)}),
        action_manager=NS(get_term=lambda k: term),
        jump=NS(xyz=torch.ones(2, 3), cfg={"link_m": 0.14}),
        device="cpu",
        num_envs=2,
        episode_length_buf=torch.tensor([0, 1]),
        step_dt=0.02,
    )
    x = v.physical_observation(env)
    assert x.shape == (2, 61)
    env.velocity_sensors.phase.fill_(3)
    env.episode_length_buf[1] += 1
    v.physical_observation(env)
    assert env.velocity_sensors.phase.tolist() == [0, 4]


@pytest.mark.parametrize(
    "mode,debug", [("a", False), ("b", True), ("b", False), ("c", True)]
)
def test_export(mode, debug, tmp_path):
    from steadybot.domain.motion import DEFAULT_MORPHOLOGY
    from steadybot.training.mjlab_pipeline.exporter import export_transformer_checkpoint
    from steadybot.training.mjlab_pipeline.robot import TORQUE_LIMITS_NM

    cfg = profile(mode)
    infos = dict(
        morphology_hash=DEFAULT_MORPHOLOGY.schema_hash,
        geometry="center55-140",
        jump={"residual": True},
        sensor_profile="physical_v1",
        velocity_schema=1,
        velocity_estimation=v.settings(cfg),
        mit_mode=cfg["actuator"]["mit_mode"],
        actuator_config=dict(torque_limits_nm=TORQUE_LIMITS_NM, dead_zone=0.02),
    )
    report = export_transformer_checkpoint(
        "Mjlab-FollowPoint-Flat-SteadyBot",
        tmp_path / "model.pt",
        tmp_path / "test.onnx",
        dict(actor_state_dict=actor(mode).state_dict(), infos=infos),
        1234,
        "int8",
        debug,
    )
    assert report["input_size"] == 64 and bool(report["velocity_output"]) == debug


def test_off_and_no_velocity_feedback():
    model = actor(None)
    obs = torch.randn(4, 2, 65)
    latent, memory, length = model.sequence(
        obs, torch.zeros(2, 16, 2, 128), torch.zeros(2)
    )
    assert model.actor_features(latent) is latent
    assert not any("velocity" in key for key in model.state_dict())
    a, b = actor("a"), actor("b")
    for x in obs[:, :, :64]:
        torch.testing.assert_close(a({"actor": x}), b({"actor": x}))
        torch.testing.assert_close(a.memory, b.memory)
    assert memory.shape == (2, 16, 2, 128) and length.tolist() == [4, 4]


def test_velocity_charts():
    from steadybot.training.mjlab_pipeline.live_viewer import _velocity_plot

    plot = _velocity_plot([[0] * 6, [1, 2, -3, 4, 5, 6]])
    assert plot.count("<polyline") == 6
    assert "VZ -3.000 / +6.000" in plot


def test_masked_labels_do_not_backpropagate():
    model = actor("b")
    inputs = torch.randn(4, 2, 64)
    dones = torch.zeros(4, 2, 1, dtype=torch.bool)
    model.replay_worlds({"actor": inputs}, torch.zeros(32, 2, 129), dones)
    pred = model.velocity_prediction
    pred.retain_grad()
    target = torch.zeros_like(pred)
    target[1, 0] = float("nan")
    keep = torch.isfinite(target).all(-1).nonzero(as_tuple=True)
    v.velocity_loss(pred[keep], target[keep], torch.ones(3)).backward()
    assert pred.grad[1, 0].norm() == 0 and pred.grad[1, 1].norm() > 0
    assert torch.isfinite(model.embedding[0].weight.grad).all()
