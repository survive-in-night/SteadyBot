from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from steadybot.training.mjlab_pipeline.live_bridge import attention_snapshot
from steadybot.training.mjlab_pipeline.paw_attention import AttentionPanel, capture
from steadybot.training.mjlab_pipeline.precision import configure_precision
from steadybot.training.mjlab_pipeline.universal_model import BodyIMUUniversal


def _policy():
    obs = TensorDict({"actor": torch.randn(4, 30)}, [4])
    model = BodyIMUUniversal(
        obs, {"actor": ["actor"]}, "actor", 6,
        hidden_dims=(128, 128), activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2},
        velocity_estimation=dict(enabled=True, hidden_dims=(64, 32),
                                 mode="auxiliary_with_actor", detach_velocity_for_actor=True),
    )
    configure_precision(model, "bf16", "int8", "int8", fine_commands=True)
    return model, obs


@pytest.mark.parametrize("age", [0, 27, 128, 512])
@torch.inference_mode()
def test_capture_matches_selected_robot_and_does_not_change_actor(age):
    policy, obs = _policy()
    if age:
        policy(obs, stochastic_output=True)
        policy._memory[:-1].normal_()
        policy._memory[-1, :, 0] = torch.tensor([500, 35, age, 11])
        policy.cursor.fill_(478)
        policy.rebase(policy.get_hidden_state()[16:-1].reshape(-1, 4, 8, 8))
    state = policy.get_hidden_state()
    prediction = policy.velocity_prediction
    sums = policy.sums.clone() if age else None
    rng = torch.get_rng_state()
    frame = capture(policy, obs, 2)
    assert not policy.diagnostics
    assert policy.velocity_prediction is prediction
    torch.testing.assert_close(policy.get_hidden_state(), state)
    torch.testing.assert_close(torch.get_rng_state(), rng)
    if age:
        torch.testing.assert_close(policy.sums, sums)
        assert policy.cursor.item() == 478
    assert all(key.startswith("attn_") and isinstance(value, np.ndarray) for key, value in frame.items())
    assert frame["attn_env_ids"].tolist() == [2]
    assert frame["attn_pool_age"].tolist() == [age]
    assert frame["attn_spatial"].shape == (1, 2, 4, 8, 8)
    assert capture(policy, obs, 4) == capture(policy, obs, -1) == {}
    policy.diagnostics = True
    policy(obs)
    ids = torch.tensor([2])
    expected = attention_snapshot(policy.attention, ids, obs["actor"])
    expected["pool_weights"], expected["pool_age"] = policy.pool_snapshot(ids)
    for key, value in expected.items():
        np.testing.assert_allclose(frame["attn_" + key], value.numpy(), atol=1e-6)


class _Gui:
    def add_folder(self, name, expand_by_default):
        assert not expand_by_default
        return nullcontext()

    def add_checkbox(self, name, initial_value):
        return SimpleNamespace(value=initial_value, on_update=lambda callback: None)

    def add_dropdown(self, name, options):
        return SimpleNamespace(value=options[0], options=options, on_update=lambda callback: None)

    def add_html(self, content):
        return SimpleNamespace(content=content)


def test_paw_panel_uses_paw_labels_and_handles_selections():
    policy, obs = _policy()
    panel = AttentionPanel(SimpleNamespace(gui=_Gui()))
    sample = capture(policy, obs, 3)
    panel.update(sample, 3)
    assert panel.sample is None
    panel.enabled.value = True
    panel.update({}, 3)
    panel.update(sample, 3)
    assert "Left hip roll reads Body IMU" in panel.html.content
    assert "Wheels" not in panel.html.content
    assert panel.html.content.count("×") == 4
    panel.freeze.value = True
    panel.head.value = "Head 4"
    panel.group.value = "Left hip roll"
    panel._render()
    assert "Env 3 · Head 4" in panel.html.content
    assert "Learned Attention Pooling · Left hip roll" in panel.html.content
    assert "H4 ·" in panel.html.content and "H2 ·" not in panel.html.content
    panel.update(sample, 1)
    assert "Waiting" in panel.html.content
    assert panel.sample is None
