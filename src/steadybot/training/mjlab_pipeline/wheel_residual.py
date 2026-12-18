"""Training-only differential drive reference for mountain ReachPoint."""

import torch

from .jump_mix import REACH
from .robot import HALF_TRACKS


def ramp(cfg, update):
    if update < cfg["start"] or update >= cfg["off"]:
        return 0.0
    return cfg["peak"] * min(
        1.0,
        (update - cfg["start"] + 1) / (cfg["full"] - cfg["start"] + 1),
        (cfg["off"] - update) / (cfg["off"] - cfg["fade"]),
    )


class WheelGuide:
    def __init__(self, j):
        u = j.cfg["universal"]
        self.cfg = u["wheel_assist"]
        self.limit = u["wheel"]["limit_rad_s"]
        self.track = HALF_TRACKS[u["geometry"]]
        self.solo = torch.arange(len(j.xyz), device=j.xyz.device) % 4 == 3
        self.scale = j.xyz.new_zeros(3)
        self.strength = j.xyz.new_zeros(len(j.xyz))
        self.phase = self.strength.long()
        self.teacher = torch.zeros_like(j.xyz[:, :2])
        self.policy = torch.zeros_like(self.teacher)
        self.final = torch.zeros_like(self.teacher)
        self.loss = 0.0
        self.legs = None
        if "leg_assist" in u:
            from .leg_residual import LegGuide
            self.legs = LegGuide(j)

    def schedule(self, update):
        if self.legs is not None:
            self.legs.schedule(update)
        self.update = update
        self.peak = ramp(self.cfg, update)
        for i, key in enumerate(("turn", "drive", "brake")):
            self.scale[i] = self.peak * self.cfg[key]

    def apply(self, j, action, off):
        # Use the same command as the actor. No oracle heading or body velocity.
        x, y = j.xyz[:, :2].unbind(1)
        length = torch.hypot(x, y)
        angle = torch.atan2(y, x)
        brake = length < self.cfg["brake_xy"]
        turn = angle.abs() > self.cfg["turn_rad"]
        self.phase.copy_(torch.where(brake, 2, (~turn).long()))
        speed = self.cfg["speed_m_s"] * x.relu().square()
        yaw = (angle * self.cfg["yaw_gain"]).clamp(-self.cfg["yaw_rad_s"], self.cfg["yaw_rad_s"])
        delta = self.track * yaw * (length / self.cfg["brake_xy"]).clamp_max(1)
        pair = torch.stack((speed - delta, speed + delta), 1)
        self.teacher.copy_((pair / (0.075 * self.limit)).clamp(-1, 1))
        enabled = (j.task == REACH) & ~self.solo & (not (off or j.manual))
        self.strength.copy_(torch.where(enabled, self.scale[self.phase], 0.0))
        if self.legs is not None:
            self.legs.apply(action, enabled)
        self.policy.copy_(action[:, 2::4])
        self.final.copy_(torch.lerp(self.policy, self.teacher, self.strength[:, None]))
        action[:, 2::4].copy_(self.final)

    def snapshot(self, ids):
        commands = torch.cat((self.policy[ids], self.teacher[ids], self.final[ids]), 1)
        return torch.cat((commands * self.limit, self.strength[ids, None],
                          self.phase[ids, None], self.solo[ids, None],
                          commands.new_tensor([self.update, self.loss]).expand(len(ids), -1)), 1)
