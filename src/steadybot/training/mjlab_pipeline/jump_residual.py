"""Jump-only assistance. PPO samples and replays the original Gaussian actions."""

import math
import torch

from .jump_mix import MixedSkills

ASSIST = ((1.0, 0.15), (0.75, 0.35), (0.5, 0.60), (0.25, 0.80), (0.0, 1.0))
LEG_SLOTS = (0, 1, 4, 5)


def expand_inputs(state, actor):
    """Insert zero connections before XYZ. New normalizer scales start at unity."""
    result = state.copy()
    keys = (
        ("embedding.0.weight",)
        if actor
        else (
            "mlp.0.weight",
            "obs_normalizer._mean",
            "obs_normalizer._var",
            "obs_normalizer._std",
        )
    )
    for key in keys:
        x = state[key]
        if x.shape[-1] != (53 if actor else 95):
            raise ValueError(f"Unexpected Jump input shape at {key}")
        fill = float(key.endswith(("_var", "_std")))
        result[key] = torch.cat(
            (x[..., :-3], x.new_full((*x.shape[:-1], 12), fill), x[..., -3:]), -1
        )
    return result


class AssistedSkills(MixedSkills):
    def __init__(self, weights):
        super().__init__(weights)
        self.bad = self.release = 0
        self.jump_rates = [-1.0] * 3

    def mix(self):
        weights = list(self.weights)
        if self.level >= 2:
            weights[4] -= 10
            weights[5] += 10
        # Redistribute five percentage points per successful unassisted window.
        for i in range(self.release):
            weights[4] -= 5
            weights[i] += 5
        return weights

    def restore(self, state, heights_changed):
        super().restore(state, heights_changed)
        for key in ("bad", "release", "jump_rates", "extra"):
            setattr(self, key, state[key])

    def observe(self, hits, trials):
        for rates, offset in ((self.rates, 0), (self.extra, 7)):
            for i in range(len(rates)):
                if trials[offset + i]:
                    rates[i] = hits[offset + i] / trials[offset + i]
        n = trials[10]
        if n < 128:
            self.streak = self.bad = 0
            return
        self.jump_rates = [hits[i] / n for i in (10, 5, 6)]
        lift, land, _ = self.jump_rates
        ok = lift >= 0.75 and land >= 0.60
        self.bad = self.bad + 1 if land < 0.35 else 0
        self.streak = self.streak + 1 if ok else 0
        if self.bad >= 2 and self.level > 1:
            self.level -= 1
            self.bad = self.release = 0
        elif self.level == 5 and ok:
            self.release = min(4, self.release + 1)
        elif self.streak >= 2 and self.level < 5:
            self.level += 1
            self.streak = 0


def features(env):
    if not hasattr(env, "jump"):
        return torch.zeros((env.num_envs, 12), device=env.device)
    j = env.jump
    # Joint geometry is defined relative to a 100-degree bend at q=0.
    term = env.action_manager.get_term("torque")
    knees = term._entity.data.joint_pos[:, term._target_ids[1::4]]
    lengths = 2 * j.cfg["link_m"] * torch.cos(math.radians(50) - knees * 0.5)
    return torch.cat(
        (
            (j.phase[:, None] == j.guide.codes).float(),
            j.guide.elapsed[:, None].clamp_max(1),
            j.support.float(),
            j.vz[:, None],
            lengths,
        ),
        1,
    )


class Guide:
    def __init__(self, j):
        self.codes = torch.arange(6, device=j.age.device)
        self.table = j.age.new_tensor(ASSIST)
        self.level = j.ticks.clone()
        self.elapsed = torch.zeros_like(j.age)
        self.reason = j.ticks.clone()
        self.lifted = j.age.bool()
        self.off = False
        self.angles = j.xyz.new_zeros((len(j.age), 4))
        self.command = self.angles.clone()
        self.bounds = (
            j.age.new_tensor([[30.0, 26.0, 30.0, 26.0], [20.0, 62.0, 20.0, 62.0]])
            * math.pi
            / 180
        )
        self.slots = self.codes.new_tensor(LEG_SLOTS)

    def reset(self, ids):
        self.elapsed[ids] = 0
        self.lifted[ids] = False
        self.level[ids] = 4
        self.angles[ids] = 0
        self.command[ids] = 0

    def begin(self, j, begin):
        self.level.masked_fill_(begin, 4 if self.off else j.level - 1)
        self.lifted.masked_fill_(begin, False)

    def blend(self, j, action):
        # The nominal crouch ramps over 160 ms. A knee spring offset supports
        # the loaded stance. Unload the wheels before starting to tuck.
        p = j.phase
        low, neutral, high = j.cfg["heights_m"]
        t = self.elapsed
        ramp = 0.5 - 0.5 * torch.cos(math.pi * ((t + 0.02) / 0.16).clamp_max(1))
        height = torch.where(p == 1, neutral + (low - neutral) * ramp, neutral)
        height = torch.where(p == 2, high, height)
        height = torch.where(p == 3, torch.where(j.vz > 0, 0.17, 0.19), height)
        height = torch.where(p == 4, 0.18, height)
        height = torch.where(p == 5, 0.18 + (neutral - 0.18) * ramp, height)
        hip = torch.acos(
            ((height - 0.025) / (2 * j.cfg["link_m"])).clamp(-1, 1)
        ) - math.radians(50)
        knee = -2 * hip + torch.where(p == 3, 0.0, 0.75 / 12)
        hip = torch.where(p == 2, -0.54 * self.bounds[1, 0], hip)
        knee = torch.where(p == 2, 0.999 * self.bounds[0, 1], knee)
        ref = torch.stack((hip, knee, hip, knee), 1)
        self.angles.copy_(ref)
        ref = ref / torch.where(ref < 0, self.bounds[1], self.bounds[0])
        assist, scale = self.table[self.level].unbind(1)
        legs = action[:, self.slots]
        mixed = (assist[:, None] * ref + scale[:, None] * legs).clamp(-1, 1)
        legs = torch.where((p > 0)[:, None], mixed, legs)
        action[:, self.slots] = legs
        self.command.copy_(legs * torch.where(legs < 0, self.bounds[1], self.bounds[0]))
        return action
