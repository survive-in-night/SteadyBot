"""First-episode expert trajectories and paired solo checks for two-stage transfer."""
import argparse
import json
import os
from pathlib import Path

import torch

from . import jump_eval


class Recorder:
    def __init__(self, key, path):
        self.key, self.path = key, path
        self.frames = []

    def record(self, obs, action, phase, alive):
        self.frames.append(torch.cat((obs[self.key], action, phase[:, None], alive[:, None]), -1))

    def save(self, skill, won):
        data = torch.stack(self.frames, 1)[won].cpu()
        ids = skill[won].cpu()
        # Store only real prefixes. Never join consecutive auto-reset episodes.
        episodes = [(int(k), row[:int(row[:, -1].sum()), :-1].clone())
                    for k, row in zip(ids, data, strict=True)]
        if not episodes or not torch.isfinite(data).all():
            raise ValueError(f"No usable demonstrations for {self.path}")
        torch.save(episodes, self.path)
        print("Saved", self.path, ids.unique(return_counts=True), flush=True)


def collect(domain, checkpoint, folder, validation=False):
    import mjlab.tasks  # noqa: F401 - register before universal imports mdp
    from . import universal
    seed = 742 if validation else 1742
    ditch = domain in ("ditch", "stop")
    scenario = checkpoint.parent / "scenario.json" if ditch else Path("modes/universal_c/jump_mix.json")
    if domain == "stop":
        if not validation:
            raise ValueError("The stop-required trial is validation only")
        scenario = Path("modes/universal_c/ditch.json")
    elif validation and ditch:
        scenario = Path(os.environ["STEADYBOT_TEACHER_DITCH"]).parent / "scenario.json"
    folder.mkdir(exist_ok=True, parents=True)

    def trial(w, policy, env, actor):
        rec = None if validation else Recorder(actor.obs_groups[0], folder / f"{domain}.pt")
        if not ditch:
            return universal.evaluate(w, policy, env, checkpoint, None, recorder=rec,
                                      seed=seed, output=folder)
        j = env.jump
        j.guide.off = True
        w.seed(seed)
        env.steadybot_episode_counters.zero_()
        env.instruments.last.fill_(-1)
        j.ditch.restore(8, 0)
        j.ditch.schedule(13000)
        if hasattr(j.ditch, "guided"):
            j.ditch.guided.zero_()
        obs, _ = w.reset()
        alive = torch.ones_like(j.task, dtype=torch.bool)
        policy.reset(alive.clone())
        won = torch.zeros_like(alive)
        cue, push, flight, bank = [torch.zeros_like(alive) for _ in range(4)]
        speed = torch.zeros_like(j.ditch.width)
        for t in range(601):
            if t:
                speed = torch.where(alive & ~cue & j.ditch.triggered, j.xy_speed, speed)
            cue |= alive & j.ditch.triggered
            push |= alive & (j.phase == 2)
            flight |= alive & (j.flight > 0)
            bank |= alive & j.ditch.crossed
            action = policy(obs)
            if rec:
                rec.record(obs, action, j.phase, alive)
            obs, _, done, _ = w.step(action)
            ended = done.flatten().bool()
            policy.reset(ended)
            won |= alive & (j.ditch.result == 1)
            alive &= ~ended & (j.ditch.result < 0)
            if t % 50 == 49 and not alive.any().item():
                break
        if rec:
            rec.save(torch.full_like(j.task, 9), won)
        report = dict(seed=seed, successes=int(won.sum()), trials=len(won), width=.45,
                      cue=int(cue.sum()), push=int(push.sum()), flight=int(flight.sum()),
                      crossed=int((bank | won).sum()),
                      median_cue_speed=float(speed[cue].median()) if cue.any() else None)
        (folder / f"{domain}.json").write_text(json.dumps(report))
        print(report, flush=True)

    jump_eval.evaluate(checkpoint, scenario=scenario, terrain_trials=ditch, callback=trial, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["mix", "ditch", "stop", "probe"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.domain == "probe":
        report = jump_eval.evaluate(args.checkpoint, jump_probe=True,
                                    scenario=Path("modes/universal_c/jump_mix.json"))
        (args.folder / "probe.json").write_text(json.dumps(report, indent=2))
    else:
        collect(**vars(args))
