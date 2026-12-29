from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
from steadybot.training.mjlab_pipeline.jump import obstacle_xy
from steadybot.training.mjlab_pipeline.precision import XY_STEP, configure_precision, set_command_precision
from steadybot.training.mjlab_pipeline.universal_model import Universal


def actor():
    cfg = load_overlay(Path("modes/universal_c/training.json"))
    return Universal(
        TensorDict({"actor": torch.zeros(1, 60)}, [1]),
        {"actor": ["actor"]}, "actor", 8, hidden_dims=(128, 128), activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2},
        velocity_estimation=cfg["velocity_estimation"],
    )


def test_fine_commands_preserve_radar_weights_and_legacy_teacher():
    a = actor()
    layer = a.embedding[-1]
    with torch.no_grad():
        layer.weight.copy_(torch.eye(16, 6))
        layer.bias.zero_()
    old_state = a.state_dict()
    param = layer.weight
    configure_precision(a, "bf16", "int8", "int8")
    distance = torch.linspace(0, .9, 91)
    cue = obstacle_xy(torch.tensor([1., 0.]).expand(91, 2), distance,
                      torch.ones_like(distance, dtype=torch.bool), {"edge_norm": .92, "span_m": .90})
    inputs = torch.cat((torch.tensor([[2.5, -4., .8]]).expand(91, 3), cue, distance[:, None]), 1)
    legacy = layer(inputs)
    assert legacy[3, 3] == legacy[40, 3]
    set_command_precision(a, True)
    a.load_state_dict(old_state, strict=True)
    assert layer.weight is param
    y = layer(inputs)
    torch.testing.assert_close(y[:, [0, 1, 2, 5]], legacy[:, [0, 1, 2, 5]])
    torch.testing.assert_close(y[:, 3:5], (inputs[:, 3:5] / XY_STEP).round() * XY_STEP)
    assert y[:, 3].unique().numel() == len(distance)
    assert (y[1:, 3] > y[:-1, 3]).all()
    decoded_distance = (y[:, 3] - .92) * (.90 / .08)
    assert (decoded_distance - distance).abs().max() < .0028
    turned = inputs.clone()
    turned[:, 3:5] = torch.tensor([0., -1.]) * cue[:, :1]
    torch.testing.assert_close(layer(turned)[:, 4], -y[:, 3])
    assert not any(proj.fine_commands for proj in a.embedding[:-1])
    teacher = deepcopy(a)
    set_command_precision(teacher, False)
    torch.testing.assert_close(teacher.embedding[-1](inputs), legacy, atol=0, rtol=0)


def test_fine_projection_gradient_replay_and_packed_export():
    a = actor()
    configure_precision(a, "bf16", "int8", "int8", fine_commands=True)
    layer = a.embedding[-1]
    obs = torch.rand(5, 16, 6) * 2 - 1
    obs[..., :3] *= 5
    with torch.inference_mode():
        expected = torch.stack([layer(t) for t in obs])
    replay = layer(obs)
    torch.testing.assert_close(replay, expected, atol=0, rtol=0)
    replay.square().mean().backward()
    assert torch.isfinite(layer.weight.grad).all()
    assert (layer.weight.grad.abs().sum(0) > 0).all()
    for precise in (False, True):
        configure_precision(a, quantization="int8", export=True, precise_export=precise, fine_commands=True)
        torch.testing.assert_close(layer(obs), expected, atol=0, rtol=0)


def test_fine_commands_onnx(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    a = actor()
    configure_precision(a, quantization="int8", export=True, precise_export=True, fine_commands=True)
    layer = a.embedding[-1]
    x = torch.linspace(-1, 1, 129)[:, None] * torch.tensor([[6., -4., 1., 1., -1., 1.]])
    path = tmp_path / "command.onnx"
    torch.onnx.export(layer, (x,), str(path), input_names=["token"], opset_version=18,
                      dynamo=False, do_constant_folding=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result, = session.run(None, {"token": x.numpy()})
    torch.testing.assert_close(torch.from_numpy(result), layer(x), atol=1e-6, rtol=0)
