"""On-policy distillation for independent Gaussian motor commands."""
from copy import deepcopy
import math
import json
import shutil
import os
from pathlib import Path
import torch
from .precision import set_command_precision


def gaussian_kl(source, reference):
    """KL(source || reference), summed across the eight independent motors."""
    mean, std = (v.float() for v in source)
    target, scale = (v.detach().to(torch.float32, copy=v.is_inference()) for v in reference)
    # expm1 avoids cancellation for nearly identical variances.
    log_var_ratio = 2 * (std.log() - scale.log())
    return .5 * (((mean - target) / scale).square()
                 + torch.expm1(log_var_ratio) - log_var_ratio).sum(-1)


def objective(current, old, demo, clipped, *, trust, ppo_weight, legacy_ppo_weight=0.):
    """Use the exact action expectation on the states visited by the student."""
    teacher = (demo[..., 2:10], demo[..., 10:18])
    valid = (torch.isfinite(demo[..., 2:18]).all(-1)
             & (teacher[1] > 0).all(-1) & (demo[..., 1] == 0))
    # Mask before computing ratios. A disabled teacher must not produce NaN gradients.
    safe = tuple(torch.where(valid[..., None], t, v.detach())
                 for t, v in zip(teacher, current, strict=True))
    # Bound the influence of states where the teachers strongly disagree.
    distill = torch.log1p(gaussian_kl(current, safe) / current[0].shape[-1])
    if demo.shape[-1] > 18:
        distill = distill * demo[..., 18].detach()
    anchor = gaussian_kl(current, old)
    weight = torch.where(demo[..., 0].bool(), ppo_weight, legacy_ppo_weight)
    return (distill + trust * anchor + weight * clipped).mean()


def domain_stats(kl, ditch):
    """Keep sums and counts so filtered mini-batches have the right weight."""
    ditch = ditch.bool().reshape_as(kl)
    return torch.stack((kl.masked_fill(ditch, 0).sum(), (~ditch).sum(),
                        kl.masked_fill(~ditch, 0).sum(), ditch.sum()))


def domain_means(stats):
    return stats[::2] / stats[1::2].clamp_min(1)


def adapt_scale(config, scale, peak, target, stopped):
    if stopped or not math.isfinite(peak) or peak > target:
        scale *= config["lr_down"]
    elif peak < target * .65:
        scale *= config["lr_up"]
    return max(config["lr_scale_min"], min(scale, config["lr_scale_max"]))


def reach_pressure(rate, guard):
    """Interpolate between ordinary training and maximum retention support."""
    if not guard or rate is None:
        return 0.
    if not 0 <= rate <= 1 or not 0 <= guard["floor"] < guard["target"] <= 1:
        raise ValueError("Invalid ReachPoint success rate or protection thresholds")
    return min(1., max(0., (guard["target"] - rate) / (guard["target"] - guard["floor"])))


def save_best(checkpoint, output, updates):
    """Rank complete paired evaluations, ignoring noisy training returns."""
    def report(name):
        return json.loads((output / f"{name}.json").read_text())

    skills = report(f"universal_{updates}")["success"]
    probe = report("probe")
    rates = [*skills.values()]
    for side in ("supine", "prone"):
        rates.append(probe[side]["stood"] / probe[side]["trials"])
    legacy = sum(rates) / len(rates)
    straight, stop = report("ditch"), report("stop")
    crossing = straight["successes"] / straight["trials"]
    stopping = stop["successes"] / stop["trials"]
    score = .5 * legacy + .25 * crossing + .25 * stopping
    summary = dict(updates=updates, checkpoint=checkpoint.name, score=score,
                   legacy=legacy, crossing=crossing, stopping=stopping)
    if (output / "course.json").exists():
        course = report("course")
        passed = course["successes"] / course["trials"]
        width = course["width"]
        # A harder course earns more for the same success rate. Never pay
        # for increasing the width alone or count an unfinished landing.
        score = (.30 * legacy + .20 * skills["reach"]
                 + .30 * passed * (.5 + .5 * min(1., width / .45))
                 + .10 * crossing + .10 * stopping)
        summary.update(score=score, reach=skills["reach"], course=passed, width_m=width,
                       course_speed=course.get("target_speed_m_s", 2.))
    data = json.dumps(summary, indent=2)
    (output / "score.json").write_text(data)
    best = checkpoint.parent / "best_mopd.json"
    if best.exists() and json.loads(best.read_text())["score"] >= score:
        return
    tmp = best.with_suffix(".pt.tmp")
    shutil.copyfile(checkpoint, tmp)
    tmp.replace(best.with_suffix(".pt"))
    tmp = best.with_suffix(".json.tmp")
    tmp.write_text(data)
    tmp.replace(best)
    print(f"[MOPD] New best at {updates} score={score:.4f}", flush=True)


def teacher_input(inputs, course, rows):
    """Restore the old speed cue for the frozen ditch teacher only."""
    if course is None or rows.start is not None or not course.cfg.get("range_command"):
        return inputs
    legacy = inputs.clone()
    xy = legacy[:, -3:-1]
    speed = (course.speed[rows] / course.command_scale[rows]).clamp_max(1.)
    enabled = course.triggered[rows] & ~course.crossed[rows]
    xy.copy_(torch.where(enabled[:, None], xy * speed[:, None] / xy.norm(dim=1, keepdim=True).clamp_min(1e-6), xy))
    return legacy


class Teachers:
    def __init__(self, actor, split, config, *, course=None):
        self.course = course
        self.config = config
        self.lr_scale = 1.
        self.reach_rate = None
        self.reach_weight = config.get("reach_weight", 1.)
        self.replay = None
        if folder := os.getenv("STEADYBOT_BC_DATA"):
            from .sequence_bc import Sequences
            self.replay = Sequences(Path(folder), priority=config.get("replay_priority"),
                                    ditch_fraction=config.get("replay_ditch_fraction", .25),
                                    focus_takeoff=config.get("replay_takeoff", False))
            print("[MOPD] BC training episodes:", {k: len(v) for k, v in self.replay.groups.items()}, flush=True)
        self.policies = []
        for domain, rows in (("DITCH", slice(None, split)), ("MIX", slice(split, None))):
            checkpoint = os.environ["STEADYBOT_TEACHER_" + domain]
            model = deepcopy(actor).eval().requires_grad_(False)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["actor_state_dict"], strict=True)
            set_command_precision(model, saved.get("infos", {}).get("compute", {}).get("fine_commands", False))
            model.reset()
            self.policies.append((rows, model))
            print(f"[MOPD] {domain} teacher: {checkpoint}", flush=True)

    def protect_reach(self, rate):
        guard = self.config.get("reach_guard")
        if not guard:
            return
        pressure = reach_pressure(rate, guard)
        self.reach_rate = rate
        self.reach_weight = self.config["reach_weight"] * (1 + pressure * (guard["max_multiplier"] - 1))
        if self.replay is not None:
            self.replay.extra_reach = round(pressure * guard["extra_replays"])
            self.replay.reach_hold_steps = guard.get("focus_hold_steps", 0)
        print(f"[MOPD] ReachPoint solo={rate} teacher weight={self.reach_weight:.3f}", flush=True)

    def restore_reach(self, checkpoint, updates, fallback):
        if "reach_guard" not in self.config:
            return
        # Checkpoints precede their solo evaluation. Prefer that matching
        # report on restart, otherwise retain the last measured rate.
        report = checkpoint.parent / "evaluations" / str(updates) / f"universal_{updates}.json"
        rate = fallback
        if report.is_file():
            trial = json.loads(report.read_text())
            expected = dict(seed=742, updates=updates, trials_per_task=128, front_only=False)
            if expected.items() <= trial["evaluation"].items():
                rate = trial["success"]["reach"]
        self.protect_reach(rate)

    @torch.no_grad()
    def score(self, obs, dest):
        # The student controls the plant. Each teacher sees its assigned
        # worlds in chronological order with an independent KV cache.
        for rows, model in self.policies:
            key = model.obs_groups[0]
            mean = model({key: teacher_input(obs[key][rows], self.course, rows)})
            model.distribution.update(mean)
            dest[rows, 2:10].copy_(mean)
            dest[rows, 10:18].copy_(model.distribution.std)

    def reset(self, done):
        for rows, model in self.policies:
            model.reset(done[rows])


class StepGuard:
    """Validate Adam's proposal on the same worlds, including the last step."""

    def __init__(self, actor, limit, patience):
        self.quantized = [m.weight for m in actor.modules() if getattr(m, "quantized", False)]
        self.limit, self.patience = limit, patience
        self.rejected = self.consecutive = self.projected = 0
        self.raw_peak = self.accepted_peak = 0.

    def reject(self):
        self.rejected += 1
        self.consecutive += 1
        return False

    @property
    def stopped(self):
        return self.consecutive >= self.patience

    @torch.no_grad()
    def apply(self, window, measure):
        # Snapshot only affected parameters and their Adam state. Never replace
        # parameter or gradient storage referenced by the CUDA graphs.
        opt = window.optimizer
        params = list(window.sums)
        tensors = list(params)
        fresh = []
        for p in params:
            if not opt.state.get(p):
                fresh.append(p)
            else:
                tensors.extend(v for v in opt.state[p].values() if torch.is_tensor(v))
        backup = [v.detach().clone() for v in tensors]
        previous = dict(zip(params, backup[:len(params)], strict=True))
        accepted = False
        try:
            window.apply()
            peak = measure()
            self.raw_peak = max(self.raw_peak, peak)
            if math.isfinite(peak) and peak > self.limit and self.quantized:
                # A tiny FP32 change can flip a code, including when a channel
                # scale changes. Keep only the offending proposal's flipped
                # entries inside their old bins, preserving all other deltas.
                for weight in self.quantized:
                    if weight not in previous:
                        continue
                    old = previous[weight]
                    code = (old / (old.abs().amax(1, True).clamp_min(1e-7) / 127)).round()
                    scale = weight.abs().amax(1, True).clamp_min(1e-7) / 127
                    changed = (weight / scale).round() != code
                    bounded = weight.clamp((code - .499) * scale, (code + .499) * scale)
                    weight.copy_(torch.where(changed, bounded, weight))
                peak = measure()
                if peak <= self.limit:
                    self.projected += 1
            if not math.isfinite(peak) or peak > self.limit:
                return self.reject()
            self.accepted_peak = max(self.accepted_peak, peak)
            self.consecutive = 0
            accepted = True
            return True
        finally:
            if not accepted:
                torch._foreach_copy_(tensors, backup)
                for p in fresh:
                    opt.state.pop(p, None)


class GradientWindow:
    """Accumulate clipped gradients without replacing CUDA graph buffers."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.sums = {}
        self.count = 0

    @torch.no_grad()
    def add(self):
        params = [v for group in self.optimizer.param_groups for v in group["params"] if v.grad is not None]
        for param in params:
            if param not in self.sums:
                self.sums[param] = torch.zeros_like(param)
        torch._foreach_add_([self.sums[v] for v in params], [v.grad for v in params])
        self.count += 1

    @torch.no_grad()
    def apply(self):
        for param, total in self.sums.items():
            if param.grad is None:
                param.grad = torch.empty_like(param)
            param.grad.copy_(total.div_(self.count))
        self.optimizer.step()
        self.sums.clear()
        self.count = 0

    def rehearse(self, actor, replay, *, worlds=8, weight=.2):
        """Add a bounded BC gradient without writing into captured PPO buffers."""
        from .sequence_bc import loss
        params = [p for p in actor.parameters() if p in self.sums and p.requires_grad]
        with torch.enable_grad():
            value = loss(actor, replay.batch(params[0].device, worlds=worlds))
            grads = torch.autograd.grad(value, params, allow_unused=True)
        pairs = [(p, g) for p, g in zip(params, grads, strict=True) if g is not None]
        scale = torch.stack([g.norm() for _, g in pairs]).norm().clamp_min(1.)
        for p, g in pairs:
            self.sums[p].add_(g / scale, alpha=weight * self.count)
        return value.detach()
