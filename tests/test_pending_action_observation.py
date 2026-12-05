import torch
import pytest
from steadybot.training.mjlab_pipeline.checkpoint_migration import append_pending_action_inputs


def test_pending_inputs_preserve_original_actor_affine_output_and_normalization():
    gen = torch.Generator().manual_seed(17)
    weight = torch.randn(128, 45, generator=gen)
    state = {'mlp.0.weight': weight, 'obs_normalizer._mean': torch.randn(1,45,generator=gen),
             'obs_normalizer._var': torch.ones(1,45), 'obs_normalizer._std': torch.ones(1,45)}
    original = {'actor_state_dict': state, 'infos': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}
    migrated = append_pending_action_inputs(original)
    actor = migrated['actor_state_dict']
    x = torch.randn(20,45,generator=gen)
    pending = torch.randn(20,8,generator=gen)
    old = (x-state['obs_normalizer._mean']) / state['obs_normalizer._std']
    new = (torch.cat((x,pending),1)-actor['obs_normalizer._mean']) / actor['obs_normalizer._std']
    torch.testing.assert_close(old @ weight.T, new @ actor['mlp.0.weight'].T)
    assert state['mlp.0.weight'].shape[1] == 45
    assert 'critic_state_dict' not in migrated and 'optimizer_state_dict' not in migrated
    with pytest.raises(ValueError):
        append_pending_action_inputs(migrated)


def test_requested_observation_is_distinct_from_delivered_action():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.mdp import requested_previous_action
    term = SimpleNamespace(raw_action=torch.full((2,8),.7), applied_normalized_action=torch.zeros(2,8))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: term))
    torch.testing.assert_close(requested_previous_action(env), torch.full((2,8),.7))
