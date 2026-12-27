"""On-policy distillation for independent Gaussian motor commands."""
from copy import deepcopy
import os
from pathlib import Path
import torch


def gaussian_kl(source, reference):
    """KL(source || reference), summed across the eight independent motors."""
    mean, std = (v.float() for v in source)
    target, scale = (v.detach().to(torch.float32, copy=v.is_inference()) for v in reference)
    # expm1 avoids cancellation for nearly identical variances.
    log_var_ratio = 2 * (std.log() - scale.log())
    return .5 * (((mean - target) / scale).square()
                 + torch.expm1(log_var_ratio) - log_var_ratio).sum(-1)


def objective(current, old, demo, clipped, *, trust, ppo_weight):
    """Use the exact action expectation on the states visited by the student."""
    teacher = (demo[..., 2:10], demo[..., 10:18])
    valid = (torch.isfinite(demo[..., 2:18]).all(-1)
             & (teacher[1] > 0).all(-1) & (demo[..., 1] == 0))
    # Mask before computing ratios. A disabled teacher must not produce NaN gradients.
    safe = tuple(torch.where(valid[..., None], t, v.detach())
                 for t, v in zip(teacher, current, strict=True))
    # Bound the influence of states where the teachers strongly disagree.
    distill = torch.log1p(gaussian_kl(current, safe) / current[0].shape[-1])
    anchor = gaussian_kl(current, old)
    return (distill + trust * anchor + ppo_weight * demo[..., 0].detach() * clipped).mean()


class Teachers:
    def __init__(self, actor, split, config):
        self.config = config
        self.replay = None
        if folder := os.getenv("STEADYBOT_BC_DATA"):
            from .sequence_bc import Sequences
            self.replay = Sequences(Path(folder))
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
    def score(self, obs, dest):
        # The student controls the plant. Each teacher sees its assigned
        # worlds in chronological order with an independent KV cache.
        for rows, model in self.policies:
            key = model.obs_groups[0]
            mean = model({key: obs[key][rows]})
            model.distribution.update(mean)
            dest[rows, 2:10].copy_(mean)
            dest[rows, 10:18].copy_(model.distribution.std)

    def reset(self, done):
        for rows, model in self.policies:
            model.reset(done[rows])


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

    def rehearse(self, actor, replay):
        """Add a bounded BC gradient without writing into captured PPO buffers."""
        from .sequence_bc import loss
        params = [p for p in actor.parameters() if p in self.sums and p.requires_grad]
        with torch.enable_grad():
            value = loss(actor, replay.batch(params[0].device, worlds=8))
            grads = torch.autograd.grad(value, params, allow_unused=True)
        pairs = [(p, g) for p, g in zip(params, grads, strict=True) if g is not None]
        scale = torch.stack([g.norm() for _, g in pairs]).norm().clamp_min(1.)
        for p, g in pairs:
            self.sums[p].add_(g / scale, alpha=.2 * self.count)
        return value.detach()
