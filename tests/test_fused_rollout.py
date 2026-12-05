import pytest
import torch
import warp as wp

from steadybot.training.mjlab_pipeline.delta_actor import delta_step
from steadybot.training.mjlab_pipeline.delta_inference import _update
from steadybot.training.mjlab_pipeline.ppo_returns import _returns


@pytest.mark.parametrize("steps", [1, 24, 53])
def test_fused_gae_matches_ppo(steps):
    wp.init()
    rng = torch.Generator().manual_seed(7)
    rewards, values = (torch.randn(steps, 16, 1, generator=rng) for _ in range(2))
    dones = torch.randint(0, 2, values.shape, generator=rng, dtype=torch.uint8)
    last = torch.randn(16, 1, generator=rng)
    returns = torch.empty_like(values)
    wp.launch(_returns, dim=16, device="cpu", inputs=[
        wp.from_torch(values), wp.from_torch(rewards), wp.from_torch(dones),
        wp.from_torch(last), 0.99, 0.95, wp.from_torch(returns)])
    advantage = torch.zeros_like(last)
    for t in reversed(range(steps)):
        discount = 0.99*(1-dones[t].float())
        advantage = rewards[t]+discount*last-values[t]+discount*0.95*advantage
        torch.testing.assert_close(returns[t], advantage+values[t])
        last = values[t]


def test_projected_delta_matches_normalized_reference():
    wp.init()
    rng = torch.Generator().manual_seed(31)
    qkv = torch.randn(8, 192, generator=rng).half()
    qkv[0].zero_()
    gates = torch.randn(8, 8, generator=rng).half()
    memory = torch.randn(8, 4, 16, 16, generator=rng)
    updated = torch.empty_like(memory)
    output = torch.empty(8, 4, 16)
    wp.launch(_update, dim=output.shape, device="cpu", inputs=[
        wp.from_torch(t) for t in (memory, qkv, gates, updated, output)])
    q, k, v = qkv.float().reshape(8, 4, 48).chunk(3, -1)
    alpha, beta = gates.float().sigmoid().unsqueeze(-1).chunk(2, 1)
    ref, state = delta_step(memory, torch.nn.functional.normalize(q, dim=-1),
                            torch.nn.functional.normalize(k, dim=-1), v, alpha, beta)
    torch.testing.assert_close(output, ref)
    torch.testing.assert_close(updated, state)
