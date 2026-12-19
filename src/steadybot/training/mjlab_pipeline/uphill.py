"""Privileged uphill reward geometry. Never used for motor references."""
from .hardware import RADIUS
import math

import torch


def support_geometry(wheels, axes, gradient, com, forward):
    # Project each terrain normal into the wheel plane before locating the
    # centre of its contact patch. A positive offset points uphill.
    normal = torch.cat((-gradient, torch.ones_like(gradient[..., :1])), -1)
    radial = normal - axes * (normal * axes).sum(-1, keepdim=True)
    contact = wheels - RADIUS * torch.nn.functional.normalize(radial, dim=-1)
    offset = ((com - contact.mean(1))[:, :2] * forward).sum(1)
    grade = (gradient.mean(1) * forward).sum(1).atan().rad2deg()
    return grade, offset


def allowance(grade, enabled):
    # Interpolate 0, 5, 10, 15 degrees of uphill grade to 0, 1, 3, 5 extra degrees.
    return (grade.clamp(0, 5) * .2 + (grade - 5).clamp(0, 10) * .4) * enabled


def adjusted_tilt(gravity, extra, start, cutoff):
    # Discount only forward pitch. Retain the original hard cutoff even
    # during simultaneous roll, and restore the original curve at high pitch.
    pitch = gravity[:, 0].clamp(0, 1).asin().rad2deg()
    threshold = start + extra
    relief = extra * torch.minimum(pitch / threshold, (cutoff - pitch) / (cutoff - threshold)).clamp(0, 1)
    effective = (pitch - relief).deg2rad()
    cosine = -gravity[:, 2]
    adjusted = cosine * effective.cos() / pitch.deg2rad().cos().clamp_min(.1)
    use = (relief > 0) & (cosine > math.cos(math.radians(cutoff)))
    return torch.where(use, adjusted.clamp_max(1), cosine), effective.sin()


def support_reward(error, grade, along, motion_credit, enabled, cfg):
    # No positive credit from parking on the slope or rolling downhill.
    quality = torch.exp(-(error / cfg["width_m"]).square())
    progress = (along / cfg["progress_m_s"]).clamp(0, 1)
    missed = ((error.abs() - cfg["width_m"]) / cfg["width_m"]).clamp(0, 1)
    return (grade / 15).clamp(0, 1) * enabled * (
        cfg["weight"] * quality * progress * motion_credit - cfg["penalty"] * missed
    )


def measure(j, env, forward, enabled, forward_speed):
    from .universal import ground

    sim = env.sim.data
    wheels = sim.geom_xpos[:, j.wheels]
    axes = sim.geom_xmat[:, j.wheels].reshape(-1, 2, 3, 3)[..., 2]
    offsets = j.slope_offsets
    samples = ground(env, wheels[:, :, None, :2] + offsets)
    gradient = (samples[:, :, :2] - samples[:, :, 2:]) / (2 * offsets[0, 0])
    grade, offset = support_geometry(wheels, axes, gradient, sim.subtree_com[:, j.base], forward)
    j.uphill_grade = grade
    j.com_offset = offset
    j.uphill_active = enabled & (grade > 0)
    # A small lead while accelerating. Shift behind the patch for deceleration.
    lead = ((j.xyz[:, 0] - forward_speed) / .5).clamp(-1, 1)
    j.com_target = lead * j.uphill_cfg["lead_m"] * j.uphill_active
    return allowance(grade, enabled)
