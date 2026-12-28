"""Balanced, causal behavior cloning from successful first episodes."""
import argparse
import random
import shutil
from pathlib import Path

import torch


class Sequences:
    def __init__(self, folder, seed=42, validation=False, priority=None, *,
                 ditch_fraction=.25, focus_takeoff=False):
        self.rng = random.Random(seed)
        if not 0 < ditch_fraction < 1:
            raise ValueError("BC replay needs both domains")
        self.ditch_fraction = ditch_fraction
        self.focus_takeoff = focus_takeoff
        self.extra_reach = 0
        self.reach_hold_steps = 0
        self.groups = {}
        for domain in ("mix", "ditch", "recovery"):
            if domain == "recovery" and not (folder / "recovery.pt").exists():
                continue
            for skill, row in torch.load(folder / f"{domain}.pt", map_location="cpu", weights_only=True):
                if row.ndim != 2 or row.shape[1] != 69 or not len(row):
                    raise ValueError("Expected 60 observations, eight actions and one phase")
                self.groups.setdefault(skill, []).append(row)
        for skill, rows in list(self.groups.items()):
            # Split whole trajectories, never adjacent fragments.
            cut = len(rows) // 8
            if validation and not cut:
                del self.groups[skill]
            else:
                self.groups[skill] = rows[:cut] if validation else rows[cut:]
        self.mix = sorted(self.groups.keys() - {9})
        if not self.mix or 9 not in self.groups:
            raise ValueError("Need both Jump Mix and ditch successes")
        self.coverage = self.mix.copy() if priority else []
        if priority:
            self.mix = [skill for skill in self.mix for _ in range(priority.get(str(skill), 1))]

    def batch(self, device, worlds=32, steps=96):
        samples = []
        ditch = round(worlds * self.ditch_fraction)
        coverage = self.coverage.copy()
        self.rng.shuffle(coverage)
        for i in range(worlds):
            protected = False
            if i < ditch:
                skill = 9
            elif coverage:
                skill = coverage.pop()
            elif i >= worlds - self.extra_reach and 7 in self.groups:
                # Only replace unreserved legacy draws, retaining all other skills.
                skill = 7
                protected = True
            else:
                skill = self.rng.choice(self.mix)
            row = self.rng.choice(self.groups[skill])
            start = self.rng.randint(0, max(0, len(row) - steps))
            if protected and self.reach_hold_steps:
                # Successful first episodes end after two seconds of holding.
                # Alternate braking/entry with steady hold. Keep the ordinary
                # ReachPoint slot uniform for navigation and long approaches.
                if (worlds - i) % 2:
                    start = max(0, len(row) - self.reach_hold_steps - steps // 2)
                else:
                    start = max(0, len(row) - steps)
            if self.focus_takeoff and i < ditch // 2:
                # Retain uniform run-up examples too. Center the other
                # sequences on the actual push, with context before the cue.
                push = (row[:, 68] == 2).nonzero()
                if len(push):
                    start = min(max(0, int(push[0, 0]) - steps // 2), max(0, len(row) - steps))
            samples.append((row, start))
        # Last-block keys themselves depend on the 16-step local window.
        past = min(528, max(start for _, start in samples))
        data = torch.zeros(past + steps, worlds, 70)
        for i, (row, start) in enumerate(samples):
            segment = row[max(0, start-past):start+steps]
            offset = max(0, past-start)
            data[offset:offset+len(segment), i, :69] = segment
            data[offset:offset+len(segment), i, 69] = 1
        return data.to(device), past


def loss(actor, batch):
    data, past = batch
    state = actor.empty_state(data, data.size(1))
    memory, age = state[:-1], state[-1, :, 0]
    with torch.no_grad():
        for i in range(0, past, 96):
            prefix = data[i:min(past, i+96)]
            _, memory, age = actor.sequence(prefix[..., :60], memory, age, prefix[..., 69] == 0)
            age = age * prefix[-1, :, 69]
    frames = data[past:]
    # Explicit boundaries also advance the causal age within the scored block.
    z, _, _ = actor.sequence(frames[..., :60], memory, age, frames[..., 69] == 0,
                             return_state=False)
    mean = actor.mlp(actor.actor_features(z))
    error = (mean - frames[..., 60:68]).square().mean(-1)
    weights = frames[..., 69] * (1 + 2 * (frames[..., 68] > 0).float())
    return ((error * weights).sum(0) / weights.sum(0).clamp_min(1)).mean()


def train(actor, folder, mix, steps):
    train_set = Sequences(folder)
    held = Sequences(folder, validation=True)
    device = next(actor.parameters()).device
    checks = [held.batch(device) for _ in range(3)]
    actor.train().requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=5e-5)
    selected = 0
    best = float("inf")
    for step in range(steps + 1):
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                score = torch.stack([loss(actor, b) for b in checks]).mean().item()
            print(f"[BC] step={step} held_out_mse={score:.8f}", flush=True)
            if score < best:
                best = score
                selected = step
                weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            value = loss(actor, train_set.batch(device))
            value.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    if not selected:
        raise RuntimeError("Held-out action error did not improve")
    state = torch.load(mix, map_location="cpu", weights_only=False)
    state["actor_state_dict"] = weights
    state["optimizer_state_dict"]["state"].clear()
    state["iter"] = 12999
    state["infos"].update(ditch_state=(8, 0), cloning_step=selected, cloning_error=best)
    shutil.copyfile(mix.parent / "training.json", folder / "training.json")
    torch.save(state, folder / "model_12999.pt")
    print(f"[BC] selected step={selected}, error={best}", flush=True)


if __name__ == "__main__":
    from . import jump_eval
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    args = parser.parse_args()

    def fit(w, policy, env, actor):
        with torch.enable_grad():
            train(actor, args.folder, args.mix, args.steps)

    jump_eval.evaluate(args.mix, stand_probe=True, callback=fit)
