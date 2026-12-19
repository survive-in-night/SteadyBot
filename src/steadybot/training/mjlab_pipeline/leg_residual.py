"""Training-only stance reference from the same delayed hardware packet as the actor."""
from .hardware import HEIGHT_OFFSET
import math

import torch

from .wheel_residual import ramp


class LegGuide:
    def __init__(self, j):
        u = j.cfg["universal"]
        self.cfg = u["leg_assist"]
        self.limit = u["wheel"].get("limit_rad_s")
        self.link = j.cfg["link_m"]
        self.height = j.cfg["heights_m"][1]
        self.slots = j.xyz.new_tensor([0, 4, 1, 5, 3, 7], dtype=torch.long)
        self.bounds = torch.deg2rad(j.xyz.new_tensor([
            [30, 30, u["knee_max_deg"], u["knee_max_deg"], 10, 10],
            [20, 20, 62, 62, 10, 10],
        ]))
        self.side = j.xyz.new_tensor([1., -1.])
        self.tilt = torch.zeros_like(j.xyz[:, :2])
        self.scale = j.xyz.new_zeros(3)
        self.strength = torch.zeros_like(j.xyz)
        self.teacher = j.xyz.new_zeros((len(j.xyz), 6))
        self.policy = torch.zeros_like(self.teacher)
        self.final = torch.zeros_like(self.teacher)
        self.losses = [0.] * 3

    def schedule(self, update):
        for i, group in enumerate(("hip", "knee", "roll")):
            self.scale[i] = ramp(self.cfg[group], update)

    def prepare(self, packet, dt):
        # Complementary filter. Downweight accelerometer corrections under shocks.
        acc = packet[:, :3]
        ax, ay, az = acc.unbind(1)
        gyro = packet[:, 3:5].clamp(-5, 5)
        measured = torch.stack((torch.atan2(ay, az), torch.atan2(-ax, torch.hypot(ay, az))), 1)
        trust = (1 - (acc.norm(dim=1) - 9.81).abs() / 3).clamp_min(0)
        estimate = torch.lerp(self.tilt + gyro * dt, measured, .04 * trust[:, None])
        self.tilt.copy_(estimate.clamp(-.45, .45).nan_to_num())
        roll, pitch = (self.tilt + .045 * gyro).clamp(-.25, .25).unbind(1)

        # Tags follow universal.pack. Preserve some loaded left/right asymmetry.
        knee_q = packet[:, 30:42:9]
        length = 2 * self.link * torch.cos(math.radians(50) - .5 * knee_q)
        offset = .6 * (length - length.mean(1, keepdim=True))
        length = self.height - HEIGHT_OFFSET + (offset - .08 * roll[:, None] * self.side).clamp(-.03, .03)
        flex = torch.acos((length / (2 * self.link)).clamp(0, 1)) - math.radians(50)
        # Compare previous wheel setpoints with measured speeds, including braking.
        speed_error = (torch.zeros_like(pitch) if self.limit is None else
                       (packet[:, 44:48:3] * self.limit - packet[:, 43:48:3]).mean(1))
        shift = (.003 * speed_error).clamp(-.055, .055) - .55 * pitch
        hip = flex + shift[:, None]
        knee = -2 * flex + .75 / 12
        # Both roll joints rotate around the same positive X axis.
        lateral = (-.5 * roll).clamp(-.12, .12)[:, None].expand(-1, 2)
        ref = torch.cat((hip, knee, lateral), 1)
        self.teacher.copy_((ref / torch.where(ref < 0, self.bounds[1], self.bounds[0])).clamp(-1, 1).nan_to_num())

    def apply(self, action, enabled):
        self.strength.copy_(enabled[:, None] * self.scale)
        self.policy.copy_(action.index_select(1, self.slots))
        alpha = self.strength[:, :, None].expand(-1, -1, 2).reshape(-1, 6)
        self.final.copy_(torch.lerp(self.policy, self.teacher, alpha))
        action.index_copy_(1, self.slots, self.final)

    def snapshot(self, ids):
        def degrees(x):
            v = x[ids]
            return torch.rad2deg(v * torch.where(v < 0, self.bounds[1], self.bounds[0]))
        return torch.cat((self.strength[ids], degrees(self.policy), degrees(self.teacher),
                          degrees(self.final), self.scale.new_tensor(self.losses).expand(len(ids), -1)), 1)
