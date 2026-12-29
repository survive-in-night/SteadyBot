"""Training-only targets in time/world order. No change to policy inputs."""

from copy import deepcopy
import math
import torch
from .hardware import HEIGHT_OFFSET


def assistance(cfg, updates):
    if not cfg:
        return 1.0
    return max(
        0.0, min(1.0, (cfg["off_after"] - updates) / (cfg["off_after"] - cfg["warmup"]))
    )


def average(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def losses(mean, targets, bounds, link, wheels=False, legs_cfg=None, hip_direction_loss=0.):
    # Compare deterministic policy outputs before the motor dead zone. Inverting
    # the dead zone on the label preserves gradients even at a zero command.
    ref = targets[..., :4]
    dead = targets[..., 4:5]
    pose, jump, move = targets[..., 5:8].unbind(-1)
    output = mean.float().tanh()
    if wheels:
        # Preserve the wheel-only layout for older ReachPoint profiles.
        # Average over samples, never divide by strength (would cancel fading).
        speed = targets[..., 9:11]
        label = speed * (1 - dead) + speed.sign() * dead
        error = (output[..., 2::4] - label).square().mean(-1)
        loss = (error * move).sum() / max(1, error.numel())
        if legs_cfg is not None:
            # Group order Hip L/R, Knee L/R, Roll L/R. Store the last two
            # labels in 5:7 to keep the shared dead zone in column 4.
            ref = torch.cat((targets[..., :4], targets[..., 5:7]), -1)
            label = ref * (1 - dead) + ref.sign() * dead
            command = torch.cat((output[..., 0::4], output[..., 1::4], output[..., 3::4]), -1)
            mse = (command - label).square().unflatten(-1, (3, 2)).mean(-1)
            weighted = (mse * targets[..., 11:14]).reshape(-1, 3).sum(0) / max(1, error.numel())
            if targets.shape[-1] >= 22:
                # Match common torque after the dead band without teaching a yaw command.
                strength = targets[..., 21]
                raw = output[..., 2::4]
                applied = raw.sign() * ((raw.abs() - dead) / (1 - dead)).clamp_min(0)
                common = (raw + (applied - raw).detach()).mean(-1)
                loss = loss + average((common - speed.mean(-1)).square() * strength, strength > 0)
            if targets.shape[-1] >= 21:
                # Restore the independent posture/jump labels, without a movement anchor.
                posture = posture_losses(output, targets[..., 14:18], dead, targets[..., 18],
                                         targets[..., 19], targets[..., 20:21], bounds, link, targets[..., 8])
                if targets.shape[-1] >= 23:
                    gain = targets[..., 22]
                    ref = targets[..., 14:18]
                    label = ref * (1 - dead) + ref.sign() * dead
                    legs = torch.cat((output[..., :2], output[..., 4:6]), -1)
                    error = (legs - label).square().mean(-1)
                    if hip_direction_loss:
                        # Each hip must clear the motor dead band in the reference
                        # direction. Stop adding pressure at 25% of the requested
                        # sweep. A neutral reference has no preferred sign.
                        hip = ref[..., ::2]
                        signed = legs[..., ::2] * hip.sign()
                        margin = dead + .25 * hip.abs() * (1 - dead)
                        shortfall = (margin - signed).relu() * (hip != 0)
                        error = error + hip_direction_loss * shortfall.square().mean(-1)
                    if targets.shape[-1] >= 26:
                        # Give each stage equal sampling priority regardless of duration.
                        # Column 22 carries the decaying assistance, 23 the phase,
                        # 24 common wheel torque and 25 the phase loss coefficient.
                        wheel = targets[..., 24:25]
                        wheel_label = wheel * (1 - dead) + wheel.sign() * dead
                        error += (output[..., 2::4] - wheel_label).square().mean(-1)
                        error += .25 * output[..., 3::4].square().mean(-1)
                        weighted_error = error * gain * targets[..., 25]
                        rise = sum(average(weighted_error, (gain > 0) & (targets[..., 23] == phase))
                                   for phase in range(4)) / 4
                    else:
                        rise = average(error * gain, gain > 0)
                    posture = (posture[0] + rise, posture[1])
                weighted = torch.cat((weighted, torch.stack(posture)))
            return torch.cat((weighted, loss.unsqueeze(0)))
        return torch.stack((loss.new_zeros(()), loss.new_zeros(()), loss))
    imitation, vertical = posture_losses(output, ref, dead, pose, jump, targets[..., 8:9], bounds, link)
    # The last action is unused. Moving jumps have their own phase references.
    anchor = average((output[..., :7] - targets[..., 9:]).square().mean(-1), move)
    return torch.stack((imitation, vertical, anchor))


def posture_losses(output, ref, dead, pose, jump, goal, bounds, link, pose_gain=None):
    legs = torch.cat((output[..., :2], output[..., 4:6]), dim=-1)
    label = ref * (1 - dead) + ref.sign() * dead

    mse = (legs - label).square().mean(-1)
    # Give short takeoff phases a signal independent of the number of holds.
    if pose_gain is None:
        imitation = average(mse, pose) + average(mse, jump)
    else:
        # Column 19 carries a gain, not a sample count. Keep short thrusts
        # visible even when almost all jump samples are still crouching.
        imitation = average(mse * pose_gain, pose)
        for mask in (jump < 0, jump > 0):
            imitation = imitation + average(mse * jump.abs(), mask)
    motor = legs.sign() * ((legs.abs() - dead) / (1 - dead)).clamp_min(0)
    # Straight-through gradient across the dead band. Predict loaded leg
    # length from knee angle, compensating the same spring offset as the guide.
    motor = legs + (motor - legs).detach()
    radians = motor * torch.where(motor < 0, bounds[1], bounds[0])
    knee = radians[..., 1::2] - 0.75 / 12
    height = HEIGHT_OFFSET + 2 * link * torch.cos(math.radians(50) - knee * 0.5)
    vertical = average(((height - goal) / 0.05).square().mean(-1), pose)
    return imitation, vertical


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
        u = env.jump.cfg.get("universal", {})
        self.hip_direction_loss = (u.get("get_up") or {}).get("hip_direction_loss", 0.)
        self.mopd = None
        if "mopd" in u:
            from .mopd import Teachers
            self.mopd = Teachers(algo.actor, env.jump.ditch.count, u["mopd"], course=env.jump.ditch)
        self.combined = u.get("focus") == "jump_mix" and "leg_assist" in u
        self.targets = algo.storage.actions.new_empty(
            (*algo.storage.actions.shape[:2], 19 if self.mopd is not None else 26 if self.combined else 16)
        )
        self.updates = 0
        self.legs_cfg = env.jump.cfg.get("universal", {}).get("leg_assist")

    def start(self, actor, saved):
        if self.teacher is None:
            self.guide=self.env.jump.guide
            if self.mopd is not None or hasattr(self.env.jump, "ditch"):
                self.guide.off = True
            if self.combined:
                self.gate = (saved or {}).get("jump_gate", {})
                self.guide.jump_factor = self.gate.get("level", 4) / 5
                self.guide.rise_factor = self.gate.get("rise_level", 4) / 5
                if hasattr(self.env.jump, "ditch"):
                    self.guide.jump_factor = self.guide.rise_factor = 0.
                    self.env.jump.ditch.schedule(self.env.ppo_updates)
            self.updates=max(0,self.env.jump.skills.updates)
            self.base_weights=self.weights.clone()
            self.guide.fade=assistance(self.cfg,self.updates)
            self.weights.copy_(self.base_weights*self.guide.fade)
            if "wheel_assist" in self.env.jump.cfg["universal"]:
                from .wheel_residual import WheelGuide
                self.guide.wheels = WheelGuide(self.env.jump)
                self.guide.wheels.schedule(self.env.ppo_updates)
                if self.guide.wheels.jump_gains is not None:
                    self.guide.robot_data = self.env.scene["robot"].data
                if self.legs_cfg is not None:
                    self.weights = self.weights.new_tensor([
                        *(self.legs_cfg[k]["loss"] for k in ("hip", "knee", "roll")),
                        self.guide.wheels.cfg["loss"],
                    ])
                    if self.combined:
                        self.weights = torch.cat((self.weights[:3], self.base_weights[:2] * self.guide.fade,
                                                  self.weights[-1:]))
                        self.weights[3] = self.base_weights[0]
                else:
                    self.weights[2] = self.guide.wheels.cfg["loss"]
            return
        self.teacher.load_state_dict(saved["teacher"] if saved else actor.state_dict())
        self.teacher.reset()
        self.updates = saved["updates"] if saved else 0
        self.guide = self.env.jump.guide
        self.guide.fade = assistance(self.cfg, self.updates)

    def state(self):
        return {"jump_gate": getattr(self, "gate", {}), "updates": self.updates, "teacher": self.teacher.state_dict() if self.teacher is not None else None}

    @torch.no_grad()
    def before_step(self, step, obs):
        if self.mopd is not None:
            d = self.env.jump.ditch
            self.targets[step, :, 0].copy_(d.active)
            # The ditch teacher never trained on solid steps. Keep PPO there.
            self.targets[step, :, 1].copy_(d.active & (d.stairs | d.crossed | (d.bearing > .35)))
            # Capture before auto-reset. Get Up shares task id 0 with Stand.
            j, cfg = self.env.jump, self.mopd.config
            weight = torch.where(j.rising, cfg.get("get_up_weight", 1.),
                                 torch.where(j.task == 7, self.mopd.reach_weight, 1.))
            self.targets[step, :, 18].copy_(weight)
            return
        if self.teacher is None:
            self.targets[step,:,9:].zero_()
            if self.guide.wheels is not None:
                self.guide.wheels.prepare(self.env.hardware, self.env.step_dt)
        else:
            self.targets[step, :, 9:].copy_(self.teacher(obs)[..., :7].tanh())
        self.targets[step, :, 4].copy_(
            self.env.action_manager.get_term("torque").dead_zone[:, 0]
        )

    def after_step(self, step, done, valid):
        target = self.targets[step]
        if self.mopd is not None:
            self.mopd.reset(done.reshape(-1).bool() | ~valid)
            return
        # The guide captures the current action before auto-reset clears phase.
        target[:, :4].copy_(self.guide.demo[:, :4])
        target[:, 5:9].copy_(self.guide.demo[:, 4:])
        target.masked_fill_(~valid[:, None], 0)
        if self.teacher is None:
            if self.combined:
                target[:, 14:18].copy_(target[:, :4])
                target[:, 18:20].copy_(target[:, 5:7])
                target[:, 20].copy_(target[:, 8])
                target[:, 8].fill_(self.guide.fade)
                # Ditch stores its own signed per-world assistance in column 19.
                if not hasattr(self.env.jump, "ditch"):
                    target[:, 19].mul_(self.guide.jump_factor)
                target[:, 21].copy_(torch.where(valid, self.guide.wheels.jump_strength, 0.))
                target[:, 22:].zero_()
                if hasattr(self.guide, "rise_demo"):
                    reference, gain = self.guide.rise_demo
                    target[:, 22].copy_(torch.where(valid, gain, 0.))
                    if hasattr(self.guide, "rise_extra"):
                        target[:, 23:26].copy_(self.guide.rise_extra)
                    else:
                        target[:, 25].fill_(4.)
                    labels = target[:, 14:18]
                    assisted = target[:, 22:23] > 0
                    labels.copy_(torch.where(assisted, reference, labels))
                    # The rise phase owns these hip/knee labels exclusively.
                    target[:, 18:20].masked_fill_(assisted, 0.)
            target[:,7].zero_()
            wheels = self.guide.wheels
            if wheels is not None:
                if wheels.legs is not None:
                    legs = wheels.legs
                    target[:, :4].copy_(legs.teacher[:, :4])
                    target[:, 5:7].copy_(legs.teacher[:, 4:])
                    target[:, 11:14].copy_(legs.strength)
                    target.masked_fill_(~valid[:, None], 0)
                target[:, 7].copy_(torch.where(valid & (wheels.jump_strength == 0), wheels.strength, 0.0))
                target[:, 9:11].copy_(torch.where(valid[:, None], wheels.teacher, 0.0))
            return
        self.teacher.reset(done.reshape(-1).bool() | ~valid)

    def finish(self):
        used = self.guide.fade
        if self.combined and hasattr(self.env.jump, "ditch"):
            # Keep fading even when the legacy Jump Mix curriculum is frozen.
            self.env.jump.ditch.schedule(self.env.ppo_updates)
        if self.teacher is None:
            if self.env.jump.skills.updates<0:
                return used
            self.env.jump.skills.updates+=1
            if self.legs_cfg is None:
                self.weights.copy_(self.base_weights*assistance(self.cfg,self.updates+1))
        self.updates += 1
        self.guide.fade = assistance(self.cfg, self.updates)
        if self.combined:
            self.weights[4].copy_(self.base_weights[1] * self.guide.fade)
        if self.guide.wheels is not None:
            wheels = self.guide.wheels
            used = wheels.peak
            wheels.schedule(self.env.ppo_updates)
            self.weights[-1] = wheels.cfg["loss"]
        return used
