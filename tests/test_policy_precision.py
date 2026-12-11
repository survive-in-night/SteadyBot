import torch
import pytest

from steadybot.training.mjlab_pipeline.precision import configure_precision


def test_qat_preserves_optimizer_and_matches_packed_weights():
    layer = torch.nn.Linear(32, 16)
    original = layer.weight
    inputs = torch.randn(64, 32)
    configure_precision(layer, quantization="int8")
    output = layer(inputs)
    output.square().mean().backward()
    assert layer.weight is original and torch.isfinite(original.grad).all()
    assert original.grad.abs().sum() > 0
    configure_precision(layer, quantization="int8", export=True)
    torch.testing.assert_close(layer(inputs), output)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_integer_rollout_matches_quantized_replay():
    layer = torch.nn.Linear(128, 128).cuda()
    configure_precision(layer, quantization="int8", inference_backend="int8")
    inputs = torch.randn(64, 128, device="cuda")
    with torch.inference_mode():
        rollout = layer(inputs)
    torch.testing.assert_close(rollout, layer(inputs), atol=1e-5, rtol=1e-5)
    with torch.inference_mode():
        layer.weight.add_(.01)
        updated = layer(inputs)
    assert not torch.equal(updated, rollout)
    torch.testing.assert_close(updated, layer(inputs), atol=1e-5, rtol=1e-5)
