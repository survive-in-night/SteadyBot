"""Training-only targets in time/world order. No change to policy inputs."""

from copy import deepcopy
import math
import torch


def assistance(cfg, updates):
    if not cfg:
        return 1.0
    return max(
        0.0, min(1.0, (cfg["off_after"] - updates) / (cfg["off_after"] - cfg["warmup"]))
    )


def losses(mean, targets, bounds, link):
    # Compare deterministic policy outputs before the motor dead zone. Inverting
    # the dead zone on the label preserves gradients even at a zero command.
    ref = targets[..., :4]
    dead = targets[..., 4:5]
    pose, jump, move = targets[..., 5:8].unbind(-1)
    output = mean.float().tanh()
    legs = torch.cat((output[..., :2], output[..., 4:6]), dim=-1)
    label = ref * (1 - dead) + ref.sign() * dead

    def average(x, mask):
        return (x * mask).sum() / mask.sum().clamp_min(1)

    mse = (legs - label).square().mean(-1)
    # Give short takeoff phases a signal independent of the number of holds.
    imitation = average(mse, pose) + average(mse, jump)
    motor = legs.sign() * ((legs.abs() - dead) / (1 - dead)).clamp_min(0)
    # Straight-through gradient across the dead band. Predict loaded leg
    # length from knee angle, compensating the same spring offset as the guide.
    motor = legs + (motor - legs).detach()
    radians = motor * torch.where(motor < 0, bounds[1], bounds[0])
    knee = radians[..., 1::2] - 0.75 / 12
    height = 0.025 + 2 * link * torch.cos(math.radians(50) - knee * 0.5)
    vertical = average(((height - targets[..., 8:9]) / 0.05).square().mean(-1), pose)
    # The last action is unused. Moving jumps have their own phase references.
    anchor = average((output[..., :7] - targets[..., 9:]).square().mean(-1), move)
    return torch.stack((imitation, vertical, anchor))


class Imitation:
    def __init__(self, algo, env, cfg):
        if (
            not getattr(algo, "world_replay", False)
            or algo.storage.num_envs % algo.num_mini_batches
        ):
            raise ValueError(
                "Jump imitation requires evenly split world replay (graph or eager)"
            )
        self.env = env
        self.cfg = cfg
        self.teacher = None if "universal" in env.jump.cfg else deepcopy(algo.actor).eval().requires_grad_(False)
        self.weights = algo.storage.actions.new_tensor(
            [cfg[k] for k in ("angles", "height", "movement")]
        )
        self.targets = algo.storage.actions.new_empty(
            (*algo.storage.actions.shape[:2], 16)
        )
        self.updates = 0

    def start(self, actor, saved):
        if self.teacher is None:
            self.guide=self.env.jump.guide
            self.updates=max(0,self.env.jump.skills.updates)
            self.base_weights=self.weights.clone()
            self.guide.fade=assistance(self.cfg,self.updates)
            self.weights.copy_(self.base_weights*self.guide.fade)
            return
        self.teacher.load_state_dict(saved["teacher"] if saved else actor.state_dict())
        self.teacher.reset()
        self.updates = saved["updates"] if saved else 0
        self.guide = self.env.jump.guide
        self.guide.fade = assistance(self.cfg, self.updates)

    def state(self):
        return {"updates": self.updates, "teacher": self.teacher.state_dict() if self.teacher is not None else None}

    @torch.no_grad()
    def before_step(self, step, obs):
        if self.teacher is None:
            self.targets[step,:,9:].zero_()
        else:
            self.targets[step, :, 9:].copy_(self.teacher(obs)[..., :7].tanh())
        self.targets[step, :, 4].copy_(
            self.env.action_manager.get_term("torque").dead_zone[:, 0]
        )

    def after_step(self, step, done, valid):
        target = self.targets[step]
        # The guide captures the current action before auto-reset clears phase.
        target[:, :4].copy_(self.guide.demo[:, :4])
        target[:, 5:9].copy_(self.guide.demo[:, 4:])
        target.masked_fill_(~valid[:, None], 0)
        if self.teacher is None:
            target[:,7].zero_()
            return
        self.teacher.reset(done.reshape(-1).bool() | ~valid)

    def finish(self):
        used = self.guide.fade
        if self.teacher is None:
            if self.env.jump.skills.updates<0:
                return used
            self.env.jump.skills.updates+=1
            self.weights.copy_(self.base_weights*assistance(self.cfg,self.updates+1))
        self.updates += 1
        self.guide.fade = assistance(self.cfg, self.updates)
        return used
