"""Nemotron-Cascade 2 §4.4 adapted to sampled joint Gaussian motor actions."""
from copy import deepcopy
import os
import torch


def objective(logp, old_logp, teacher_logp, clipped=None, ditch=None, independent=None):
    with torch.no_grad():
        ratio = (logp - old_logp).exp()
        valid = (ratio >= .5) & (ratio <= 2.) & torch.isfinite(teacher_logp)
        weight = torch.where(valid, ratio * (teacher_logp - logp), 0.)
    distill = -weight * logp
    if clipped is None:
        return distill.mean()
    return (distill * (1 - independent) + clipped * ditch).mean()


class Teachers:
    def __init__(self, actor, split):
        self.policies = []
        for domain, rows in (("DITCH", slice(None, split)), ("MIX", slice(split, None))):
            checkpoint = os.environ["STEADYBOT_TEACHER_" + domain]
            model = deepcopy(actor).eval().requires_grad_(False)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["actor_state_dict"], strict=True)
            model.reset()
            self.policies.append((rows, model))
            print(f"[MOPD] {domain} teacher: {checkpoint}", flush=True)

    @torch.no_grad()
    def score(self, obs, actions, dest):
        # The student controls the plant. Each teacher sees its assigned
        # worlds in chronological order with an independent KV cache.
        for rows, model in self.policies:
            key = model.obs_groups[0]
            mean = model({key: obs[key][rows]})
            model.distribution.update(mean)
            dest[rows].copy_(model.get_output_log_prob(actions[rows]).flatten())

    def reset(self, done):
        for rows, model in self.policies:
            model.reset(done[rows])
