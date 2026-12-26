"""Independent Jump Mix evaluation in a fresh simulator."""

import hashlib
import torch


def advance(previous, iteration, report):
    """Only paired independent successes can reduce the jump teacher."""
    if iteration <= previous.get("iteration", -1):
        return previous
    passed = True
    for name in ("stationary", "moving"):
        row = report[name]
        if row["trials"] != 128 or not 0 <= row["landed"] <= row["lift"] <= 128:
            raise ValueError("Invalid solo jump counts")
        passed &= row["lift"] >= 96 and row["landed"] >= 77
    streak = previous.get("streak", 0) if previous.get("iteration") == iteration - 100 else 0
    streak = streak + 1 if passed else 0
    level = max(0, previous.get("level", 4) - int(streak >= 2))
    rise = previous.get("rise_streak", 0) if previous.get("iteration") == iteration - 100 else 0
    ready = all(report.get(side, {}).get("trials") == 128 and 77 <= report[side]["stood"] <= 128
                for side in ("supine", "prone"))
    rise = rise + 1 if ready else 0
    return dict(iteration=iteration, streak=streak % 2, level=level, report=report,
                rise_level=max(0, previous.get("rise_level", 4) - int(rise >= 2)), rise_streak=rise % 2)


@torch.inference_mode()
def trial(w, policy, env):
    # Preserve the original 0.8 report for the assistance gate and historical comparisons.
    reports = {str(z): _trial(w, policy, env, z) for z in (0.8, 0.6, 1.0)}
    if len({r["physical_starts"] for r in reports.values()}) != 1:
        raise RuntimeError("Unpaired jump starts across Z")
    return dict(reports["0.8"], by_z=reports)


@torch.inference_mode()
def _trial(w, policy, env, z):
    j = env.jump
    j.probe_z = z
    env.ppo_updates = 3801
    j.skills.updates = 2000
    j.guide.off = True
    j.guide.fade = 0.0
    j.evaluation = True
    j.get_up_probe = bool(j.get_up)
    assert j.guide.wheels is None
    w.seed(742)
    env.steadybot_episode_counters.zero_()
    obs, _ = w.reset()
    policy.reset(torch.ones_like(j.task, dtype=torch.bool))
    initial = (
        torch.cat(
            [
                env.sim.data.qpos.clone(),
                env.sim.data.qvel.clone(),
                env.action_manager.get_term("torque").mit_gains,
                j.xyz,
            ],
            1,
        )
        .cpu()
        .numpy()

    )
    fingerprint = hashlib.sha256(initial).hexdigest()
    if not torch.allclose(j.xyz[512:, 2], torch.full_like(j.xyz[512:, 2], z)):
        raise RuntimeError("Incorrect jump command")
    from .jump import targets
    goal = targets(j.xyz[512, 2], j.cfg)[1].item()
    if j.get_up_probe:
        gravity = env.scene["robot"].data.projected_gravity_b
        if not (j.rising[:256].all() and (gravity[:128, 0] < -.99).all()
                and (gravity[128:256, 0] > .99).all()):
            raise RuntimeError("Incorrect supine/prone starting orientations")
        times = torch.zeros(256, device=env.device)
    alive = torch.ones_like(j.task, dtype=torch.bool)
    stats = torch.zeros((768, 7), device=env.device)
    for i in range(500):
        obs, _, done, _ = w.step(policy(obs))
        ended = done.flatten().bool()
        policy.reset(ended)
        if j.get_up_probe:
            hit = alive[:256] & j.probe_stood[:256]
            times.masked_fill_(hit, (i + 1) * env.step_dt)
        alive &= ~ended
        stats = torch.maximum(
            stats,
            torch.stack(
                [
                    j.phase == 1,
                    j.phase == 2,
                    j.flight > 0,
                    j.landings > 0,
                    j.peak,
                    j.flight,
                    j.guide.strength,
                ],
                1,
            )
            * alive[:, None],
        )
    if stats[:, 6].max().item() != 0:
        raise RuntimeError("Assisted jump in solo evaluation")
    result = dict(starts=fingerprint, seed=742, z=z, target_m=goal,
                  physical_starts=hashlib.sha256(initial[:, :-3].tobytes()).hexdigest())
    for name, b in zip(["stationary", "moving"], stats[512:].cpu().split(128)):
        peak = b[b[:, 2] > 0, 4]
        result[name] = dict(
            trials=len(b),
            prepared=int(b[:, 0].sum()),
            pushed=int(b[:, 1].sum()),
            lift=int(b[:, 2].sum()),
            landed=int(b[:, 3].sum()),
            peak_m=float(peak.mean()) if len(peak) else None,
            mean_abs_error_m=float((peak - goal).abs().mean()) if len(peak) else None,
        )
    if j.get_up_probe:
        for name, t in zip(("supine", "prone"), times.cpu().split(128)):
            valid = t[t > 0]
            result[name] = dict(trials=len(t), stood=len(valid),
                                mean_s=valid.mean().item() if len(valid) else None)
    return result


@torch.inference_mode()
def teacher_trial(w, env):
    """Run the recovery controller alone, including motor limits and delays."""
    j = env.jump
    j.evaluation = j.get_up_probe = j.teacher_probe = True
    j.guide.off = True
    assert hasattr(j, "rise_table") and env.num_envs == 256
    w.seed(742)
    env.steadybot_episode_counters.zero_()
    w.reset()
    assert j.rising.all() and (j.rise_side[:128] == 1).all() and (j.rise_side[128:] == -1).all()
    alive = torch.ones_like(j.rising)
    action = j.age.new_zeros((256, 8))
    counts = j.age.new_zeros((256, 6))
    for step in range(round(j.get_up["timeout_s"] / env.step_dt)):
        _, _, done, _ = w.step(action)
        assert j.guide.rise_demo[1].min() == 1
        measures = torch.stack((j.support.all(1), j.rise_up > .99, j.probe_stood,
                                torch.where(j.probe_stood, j.get_up['hold_s'], j.rise_hold), j.actual, j.vz), 1)
        counts = torch.maximum(counts, measures * alive[:, None])
        alive &= ~done.flatten().bool()
    result = {}
    for name, b in zip(("supine", "prone"), counts.cpu().split(128)):
        result[name] = dict(trials=128, both=int(b[:, 0].sum()), upright=int(b[:, 1].sum()),
                            stood=int(b[:, 2].sum()), peak_hold=float(b[:, 3].max()),
                            peak_height=float(b[:, 4].max()), peak_vz=float(b[:, 5].max()))
    return result
