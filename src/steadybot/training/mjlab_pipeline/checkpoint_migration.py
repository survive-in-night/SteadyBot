"""Explicit actor-only migration for the experimental pending-command input."""
from copy import deepcopy
import torch


def append_pending_action_inputs(checkpoint):
    result = deepcopy(checkpoint)
    actor = result['actor_state_dict']
    weight = actor['mlp.0.weight']
    if weight.shape[1] != 45:
        raise ValueError('expected legacy 45-input actor; refusing repeated migration')
    actor['mlp.0.weight'] = torch.cat((weight, weight.new_zeros((weight.shape[0], 8))), dim=1)
    for key, fill in (('_mean', 0), ('_var', 1), ('_std', 1)):
        name = 'obs_normalizer.' + key
        value = actor[name]
        if value.shape != (1, 45):
            raise ValueError('unexpected normalizer layout')
        actor[name] = torch.cat((value, value.new_full((1, 8), fill)), dim=1)
    result['infos']['actor_only_migration'] = True
    result['infos']['observation_experiment'] = 'pending_action_53_v1'
    result.pop('optimizer_state_dict', None)
    result.pop('critic_state_dict', None)
    return result
