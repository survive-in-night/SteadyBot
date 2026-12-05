import pytest
import torch

from steadybot.training.mjlab_pipeline.actions import delayed_action_indices


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_configured_delay_and_positive_jitter_replay_older_commands(delay):
    ring = torch.zeros((delay + 2, 2), dtype=torch.long)
    next_write = 0
    for step in range(1, 12):
        ring[next_write] = step
        next_write = (next_write + 1) % len(ring)
        indices = delayed_action_indices(next_write, len(ring), delay, torch.tensor([0, 1]))
        actual = ring[indices, torch.arange(2)]
        expected = torch.tensor([max(0, step - delay), max(0, step - delay - 1)])
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("base,jitter,size", [
    (0, (0, 2), 2), (3, (0, 2), 5), (-1, (0, 1), 2),
    (0, (-1, 1), 2), (0, (1, 0), 2), (0, (0, 0.5), 2),
])
def test_invalid_delays_cannot_silently_wrap_to_newer_commands(base, jitter, size):
    from steadybot.training.mjlab_pipeline.actions import validate_delay_range
    with pytest.raises(ValueError):
        validate_delay_range(base, jitter, size)


def test_partial_reset_clears_only_selected_world_command_history():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.actions import SteadyBotTorqueAction
    names = ("_raw_actions", "_applied_normalized", "_applied_torque",
             "_delivered_torque", "_backlash_remaining", "_previous_target_sign")
    term = SimpleNamespace(**{name: torch.ones(3, 8) for name in names})
    term._delay = torch.ones(2, 3, 8)
    SteadyBotTorqueAction.reset(term, torch.tensor([1]))
    for name in names:
        value = getattr(term, name)
        assert torch.all(value[1] == 0)
        assert torch.all(value[[0, 2]] == 1)
    assert torch.all(term._delay[:, 1] == 0)
    assert torch.all(term._delay[:, [0, 2]] == 1)
