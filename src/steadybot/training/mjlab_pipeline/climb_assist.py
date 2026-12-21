"""Training-only response to sustained wheel load or rollback, using actor sensors."""
from .hardware import RADIUS
import math

import torch


class ClimbAssist:
    def __init__(self, j):
        self.cfg = j.cfg["universal"]["climb_assist"]
        self.state = j.xyz.new_zeros((len(j.xyz), 5))
        self.speed, self.load, self.duration, self.activity, self.prepare_weight = (self.state[:, i] for i in range(5))
        self.dt = 0.

    def reset(self, ids):
        self.state[ids] = 0

    def observe(self, packet, limit, dt):
        # A proxy for resistance, never a lookup into the simulator heightfield.
        self.dt = dt
        omega = packet[:, 43:48:3].mean(1)
        error = packet[:, 44:48:3].mean(1) * limit - omega
        confidence = packet[:, 56].clamp(0, 1)
        speed = torch.lerp(RADIUS * omega, packet[:, 54], confidence)
        alpha = 1 - math.exp(-dt / self.cfg["filter_s"])
        self.speed.lerp_(speed.nan_to_num().clamp(-2, 2), alpha)
        self.load.lerp_(error.nan_to_num().clamp(-2, 2), alpha)

    def coordinate(self, legs, speed, eligible, wheel_scale):
        cfg = self.cfg
        # The unmodified policy remains in control of turns, stops and recovery.
        pitch = legs.tilt[:, 1]
        stable = (legs.tilt.norm(dim=1) < .16) & (speed > .12)
        active = eligible & stable & (wheel_scale > 0)
        slow = ((.45 * speed - self.speed) / .20).clamp(0, 1)
        resistance = (self.load / cfg["load_rad_s"]).clamp(0, 1)
        retreat = (-self.speed / .09).clamp(0, 1)
        evidence = slow * torch.maximum(resistance, retreat)
        self.duration.copy_(torch.where(active & (evidence > .15),
                                        self.duration + self.dt, 0.))
        # Ramp in after persistent evidence, and release smoothly as speed recovers.
        desired = evidence * (self.duration / cfg["prepare_s"]).clamp(0, 1)
        self.activity.lerp_(desired, min(1., self.dt / cfg["prepare_s"]))
        self.activity.masked_fill_(~active, 0.)
        ready = (pitch / math.radians(cfg["pitch_deg"])).clamp(0, 1)
        self.prepare_weight.copy_(self.activity * (1 - ready))

        shape_climb_legs(legs, self.activity, self.prepare_weight, cfg)

        # Reduce the common velocity only. Never force reverse or cancel steering.
        return speed * (1 - .85 * self.prepare_weight)


def shape_climb_legs(legs, activity, prepare, cfg):
    # Shorten both legs symmetrically while preserving their differential.
    # Negative hip correction follows the matched uphill stance trials.
    knee = legs.teacher[:, 2:4]
    q = knee * torch.where(knee < 0, legs.bounds[1, 2:4], legs.bounds[0, 2:4])
    angle = math.radians(50) - q * .5
    delta = (angle.cos() - activity[:, None] * cfg["shorten_m"] /
             (2 * legs.link)).clamp(-1, 1).acos() - angle
    for sl, change in ((slice(0, 2), delta - prepare[:, None] *
                        math.radians(cfg["hip_deg"])), (slice(2, 4), -2 * delta)):
        original = legs.teacher[:, sl]
        pos, neg = legs.bounds[:, sl]
        ref = original * torch.where(original < 0, neg, pos) + change
        adjusted = (ref / torch.where(ref < 0, neg, pos)).clamp(-1, 1)
        original.copy_(torch.where(activity[:, None] > 0, adjusted, original))
