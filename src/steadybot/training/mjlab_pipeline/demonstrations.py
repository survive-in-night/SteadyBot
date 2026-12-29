"""First-episode expert trajectories and paired solo checks for two-stage transfer."""
import argparse
import json
import os
from pathlib import Path

import torch

from . import jump_eval
from .ditch import SOLO_SEED, SOLO_TRIALS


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


@torch.inference_mode()
def record_recovery(w, policy, env, actor, folder, seed):
    """Keep only successful first attempts, separately for back and belly."""
    j = env.jump
    j.probe_z = .8
    env.ppo_updates = 3801
    j.skills.updates = 2000
    j.guide.off, j.guide.fade = True, 0.
    j.evaluation = j.get_up_probe = True
    w.seed(seed)
    env.steadybot_episode_counters.zero_()
    obs, _ = w.reset()
    policy.reset(torch.ones_like(j.task, dtype=torch.bool))
    if not j.rising[:256].all():
        raise RuntimeError("Get Up probe worlds missing")
    rec = Recorder(actor.obs_groups[0], folder / "recovery.pt")
    alive = torch.ones_like(j.task[:256], dtype=torch.bool)
    won = torch.zeros_like(alive)
    for _ in range(round(j.get_up["timeout_s"] / env.step_dt)):
        action = policy(obs)
        rec.record(obs[:256], action[:256], j.phase[:256], alive)
        obs, _, done, _ = w.step(action)
        ended = done.flatten().bool()
        policy.reset(ended)
        won |= alive & j.probe_stood[:256]
        alive &= ~ended[:256] & ~won
    if won.any():
        rec.save(10 + torch.arange(256, device=alive.device) // 128, won)
    else:
        print("No successful Get Up demonstrations. Using on-policy teacher only.")


def collect(domain, checkpoint, folder, validation=False, rise_cm=None):
    import mjlab.tasks  # noqa: F401 - register before universal imports mdp
    from . import universal
    seed = SOLO_SEED if validation else 1742
    if rise_cm is not None and (domain != "stairs" or not validation):
        raise ValueError("Choose a riser height only for an independent stair evaluation")
    ditch = domain in ("ditch", "stop", "course", "stairs")
    scenario = checkpoint.parent / "scenario.json" if ditch else Path("modes/universal_c/jump_mix.json")
    if domain in ("stop", "course", "stairs"):
        if not validation:
            raise ValueError("The stop-required trial is validation only")
        scenario = Path("modes/universal_c") / ("stairs.json" if domain == "stairs" else "ditch.json")
    elif validation and ditch:
        scenario = Path(os.environ["STEADYBOT_TEACHER_DITCH"]).parent / "scenario.json"
    folder.mkdir(exist_ok=True, parents=True)

    def trial(w, policy, env, actor):
        if domain == "recovery":
            if validation:
                raise ValueError("Use probe for independent recovery evaluation")
            return record_recovery(w, policy, env, actor, folder, seed)
        rec = None if validation else Recorder(actor.obs_groups[0], folder / f"{domain}.pt")
        if not ditch:
            return universal.evaluate(w, policy, env, checkpoint, None, recorder=rec,
                                      seed=seed, output=folder)
        j = env.jump
        j.guide.off = True
        w.seed(seed)
        env.steadybot_episode_counters.zero_()
        env.instruments.last.fill_(-1)
        level = 0 if domain == "stairs" else 8
        if validation:
            snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
            saved = snapshot["infos"]
            updates = snapshot["iter"] + 1
            del snapshot
            config = saved["jump"]["universal"].get("ditch", {})
            # Keep historical gates reproducible after switching to solver-rate liftoff.
            j.ditch.cfg["substep_takeoff"] = config.get("substep_takeoff", False)
            if domain == "stairs":
                target = saved.get("stair_target_m", .02) if rise_cm is None else rise_cm / 100
                levels = j.ditch.cfg["widths_m"]
                level = min(range(len(levels)), key=lambda i: abs(levels[i] - target))
                if abs(levels[level] - target) > 1e-5:
                    raise ValueError("Requested stair height is missing from the evaluation profile")
            if codec := config.get("range_command"):
                j.ditch.cfg["range_command"] = codec
        if domain == "course":
            level = saved["ditch_state"][0]
            # A promotion snapshot resumes on the next width. Re-evaluating
            # that checkpoint must still reproduce the course it passed.
            last = saved.get("ditch_solo")
            if last and last["updates"] == updates:
                level = last["level"]
            if config["widths_m"] != j.ditch.cfg["widths_m"] or config["approach_m"] != j.ditch.cfg["approach_m"]:
                raise ValueError("Validation course geometry differs from training")
            j.ditch.cfg["yaw_range_deg"] = config["yaw_by_level_deg"][level]
            j.ditch.cfg["speed"] = (config["speed_by_level"][level]
                                    if "speed_by_level" in config else config["speed"])
            if "actor_xy_by_level" in config:
                j.ditch.command_scale.fill_(j.ditch.cfg["speed"] / config["actor_xy_by_level"][level])
        j.ditch.restore(level, 0)
        j.ditch.schedule(13000)
        if hasattr(j.ditch, "guided"):
            j.ditch.guided.zero_()
        obs, _ = w.reset()
        if domain == "course" and (
            env.num_envs != SOLO_TRIALS or not j.guide.off or j.ditch.guided.any()
            or j.ditch.help_scale.item() != 0 or not (j.ditch.width == j.ditch.target).all()
        ):
            raise RuntimeError("Expected 128 unassisted trials at the saved ditch width")
        alive = torch.ones_like(j.task, dtype=torch.bool)
        policy.reset(alive.clone())
        won = torch.zeros_like(alive)
        cue, push, flight, bank, settled = [torch.zeros_like(alive) for _ in range(5)]
        middle = torch.zeros_like(alive)
        speed = torch.zeros_like(j.ditch.width)
        departure = torch.zeros_like(speed)
        launch_speed = torch.zeros_like(speed)
        for t in range(601):
            if t:
                speed = torch.where(alive & ~cue & j.ditch.triggered, j.xy_speed, speed)
            cue |= alive & j.ditch.triggered
            push |= alive & (j.phase == 2)
            if domain == "course":
                settled |= alive & j.ditch.settled
                first = alive & ~flight & (j.flight > 0)
                departure = torch.where(first, j.ditch.launch_distance, departure)
                launch_speed = torch.where(first, j.ditch.launch_speed, launch_speed)
            flight |= alive & (j.flight > 0)
            if domain == "stairs":
                middle |= alive & j.ditch.second_step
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
        report = dict(seed=seed, successes=int(won.sum()), trials=len(won), width=j.ditch.cfg["widths_m"][level],
                      yaw_range_deg=j.ditch.cfg.get("yaw_range_deg", 0.),
                      target_speed_m_s=j.ditch.cfg["speed"],
                      cue=int(cue.sum()), push=int(push.sum()), flight=int(flight.sum()),
                      crossed=int((bank | won).sum()),
                      median_cue_speed=float(speed[cue].median()) if cue.any() else None)
        if domain == "stairs":
            report.update(steps=2, rise_m=report.pop("width"), tread_m=j.ditch.tread,
                          middle_support=int(middle.sum()),
                          stopped_after_flight=int((flight & won).sum()))
        if domain == "course":
            report.update(level=level, updates=updates, assisted=False, deterministic=True)
            # Report the first confirmed flight, using the earlier departure
            # frame. Thresholds belong to the student's training profile.
            band = config.get("flight", {}).get("ideal_departure_m")
            if band:
                near, far = band
                timely = flight & (departure >= near) & (departure <= far)
                report.update(timely=int(timely.sum()), departure_band_m=band,
                              timely_2_6cm=int((flight & (departure >= .02) & (departure <= .06)).sum()),
                              timely_landed=int((timely & (settled | won)).sum()),
                              timely_stopped=int((timely & won).sum()),
                              median_departure_m=float(departure[flight].median()) if flight.any() else None,
                              median_launch_vx=float(launch_speed[flight].median()) if flight.any() else None)
        name = domain if rise_cm is None else f"stairs_{rise_cm}cm"
        (folder / f"{name}.json").write_text(json.dumps(report))
        print(report, flush=True)

    jump_eval.evaluate(checkpoint, scenario=scenario, terrain_trials=ditch,
                       jump_probe=domain == "recovery", callback=trial, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["mix", "ditch", "stop", "probe", "recovery", "course", "stairs"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--rise-cm", type=int, choices=range(2, 16))
    args = parser.parse_args()
    if args.rise_cm is not None and (args.domain != "stairs" or not args.validation):
        parser.error("--rise-cm requires stairs --validation")
    if args.domain == "probe":
        report = jump_eval.evaluate(args.checkpoint, jump_probe=True,
                                    scenario=Path("modes/universal_c/jump_mix.json"))
        (args.folder / "probe.json").write_text(json.dumps(report, indent=2))
    else:
        collect(**vars(args))
