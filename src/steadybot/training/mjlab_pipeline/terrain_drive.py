"""Terrain signals for ground driving only. No privileged input reaches the actor."""

from .hardware import RADIUS
import torch


def terrain_factors(samples, center, direction, radius, cfg):
    gradient = (samples[:, :2] - samples[:, 2:]) / (2 * radius)
    uphill = ((gradient * direction).sum(1) / cfg["full_grade"]).clamp(0, 1)
    # Opposite slopes can cancel at the crown of a bump.
    relief = (samples - center[:, None]).abs().amax(1)
    height_weight = 1 - (1 - cfg["min_height_weight"]) * (
        relief / cfg["relief_m"]
    ).clamp_max(1)
    return uphill, height_weight


def gravity_credit(torque, slope, climb, support, mass, weight):
    # The two wheels share mg sin(theta). Cap credit at the required torque
    # and pay only on fresh elevation gain, never for spinning in place.
    load = RADIUS * mass * 9.81 * .5 * slope / torch.sqrt(1 + slope.square())
    fraction = (torque.mean(1) / load.clamp_min(.02)).clamp(0, 1)
    return fraction * (slope > 0) * support.all(1) * climb / weight


class TerrainDrive:
    def __init__(self, zero, cfg):
        self.cfg = cfg
        self.prev = zero.new_zeros((len(zero), 2, 3))
        self.peak = zero.clone()
        self.slip_time = zero.new_zeros((len(zero), 2))
        self.stuck_time = zero.clone()
        self.ready = zero.bool()
        self.rollback_time = zero.clone()
        self.rollback_cost = zero.clone()
        self.along = zero.clone()
        self.climb_delay = zero.clone()

    def reset(self, ids):
        self.ready[ids] = False
        for timer in (self.stuck_time, self.rollback_time, self.rollback_cost, self.along, self.climb_delay, self.slip_time):
            timer[ids] = 0

    def step(
        self,
        dt,
        wheels,
        ground_z,
        direction,
        forward,
        omega,
        contact,
        active,
        aligned,
        new_route,
        grade=None,
        approach_weight=1.,
    ):
        cfg = self.cfg
        valid = self.ready & ~new_route
        delta = (wheels - self.prev) / dt
        self.prev.copy_(wheels)
        self.ready.fill_(True)
        along = (delta[:, :, :2].mean(1) * direction).sum(1)
        # Keep a high-water mark even while backing up or braking.
        gain = (ground_z - self.peak).clamp(0, dt * 0.8)
        self.peak = torch.where(valid, torch.maximum(self.peak, ground_z), ground_z)
        enabled = active & valid & contact.any(1)
        climb = gain / dt * enabled * (along / 0.15).clamp(0, 1)

        # Only reward dual contact while gaining new height. A single
        # supporting wheel during a climb incurs a small cost, not a reset.
        self.support_gain = 0.
        if "dual_support" in cfg and grade is not None:
            both = contact.all(1)
            self.support_gain = cfg["dual_support"] * grade * (climb * both - .25 * (enabled & ~both))

        # Compare each supported wheel with its own centre travel, including grade.
        vx = (delta[:, :, :2] * forward[:, None]).sum(2)
        rolling = vx.sign() * torch.hypot(vx, delta[:, :, 2])
        excess = (RADIUS * omega.abs() - rolling.abs() - cfg["slip_m_s"]).relu()
        trying = enabled & aligned
        self.slip_time = torch.where(
            contact & trying[:, None] & (excess > 0), self.slip_time + dt, 0.0
        )
        slip = (excess.clamp_max(1) * (self.slip_time > cfg["slip_s"])).amax(1)
        if grade is not None:
            # Accumulate only while slow and failing to accelerate. Decay on recovery.
            blocked = enabled & (grade > 0) & (along < .20) & (along - self.along < .5 * dt)
            self.climb_delay = torch.where(valid & enabled & (grade > 0),
                (self.climb_delay + torch.where(blocked, dt, -2 * dt)).clamp(0, .8), 0.)
        self.along = torch.where(valid, along, 0.)
        stopped = along.abs() < .05
        self.stuck_time = torch.where(
            trying & stopped & (approach_weight > 0), self.stuck_time + dt, 0.
        )
        # A short reverse correction is useful for balance. Penalize only
        # sustained retreat from an uphill command including the braking approach.
        if grade is not None and "rollback" in cfg:
            retreat = enabled & (grade > 0) & (along <= -.05)
            self.rollback_time = torch.where(retreat, self.rollback_time + dt, 0.)
            ramp = ((self.rollback_time - cfg["rollback_s"]) / .5).clamp(0, 1)
            self.rollback_cost = cfg["rollback"] * grade * ramp * (-along / .3).clamp(0, 1)
        stuck = (self.stuck_time - cfg["stall_s"]).clamp(0, 1)
        # Do not charge twice for the same stalled wheel.
        return cfg["climb"] * climb, torch.maximum(
            cfg["slip"] * slip, cfg["stuck"] * stuck * approach_weight
        )
