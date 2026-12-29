"""Reward the run-up and flight over a gap without changing the actor command."""
import math

import torch


class GapRewards:
    def __init__(self, course):
        self.cfg = course.cfg["gap_rewards"]
        if not course.cfg.get("overspeed"):
            raise ValueError("Gap rewards require approach speed limits")
        if not (0 < self.cfg["preload_speed_ratio"] <= 1 and all(
            math.isfinite(self.cfg[k]) and self.cfg[k] >= 0
            for k in ("preload_cost_per_s", "range_bonus", "clean_landing_bonus")
        )):
            raise ValueError("Invalid gap speed ratio or reward weight")
        self.goal = torch.zeros_like(course.width)
        self.start_rear = torch.zeros_like(course.width)
        self.start_x = torch.zeros_like(course.width)
        self.best = torch.zeros_like(course.width)
        self.air = torch.zeros_like(course.active)
        self.direct = torch.zeros_like(course.active)

    def reset(self, ids):
        for field in (self.goal, self.start_rear, self.start_x, self.best, self.air, self.direct):
            field[ids] = 0

    def landing_goal(self, course, goal, landed):
        # Z returns to the standing command at touchdown, before the recovery
        # timer finishes. Retain the requested height only for landing scores.
        gap = course.active & ~course.stairs & course.triggered
        self.goal.copy_(torch.where(gap & ~course.crossed & (goal > 0), goal, self.goal))
        use_saved = gap & course.crossed & landed & (self.goal > 0)
        return torch.where(use_saved, self.goal, goal), use_saved

    def step(self, course, j, env, rear, gap, failed, landed):
        cfg = self.cfg
        active = course.active & ~course.stairs & course.triggered & ~failed
        vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
        preload = active & ~course.crossed & (j.phase == 1) & j.left & j.right
        floor = course.speed * cfg["preload_speed_ratio"]
        loss = (1 - vx / floor.clamp_min(1e-6)).clamp(0, 1)
        j.terms["travel"] -= cfg["preload_cost_per_s"] * torch.where(preload, loss, 0.)

        # The trailing wheel must advance across the gap. Limit the credited
        # distance by COM travel so swinging the legs forward cannot earn it.
        x = env.sim.data.subtree_com[:, j.base, 0]
        start = active & j.departing & course.launched & ~course.crossed
        self.start_rear.copy_(torch.where(start, rear, self.start_rear))
        self.start_x.copy_(torch.where(start, x, self.start_x))
        over = course.cfg["overspeed"]
        excess = course.launch_speed - course.speed - over["margin_m_s"]
        scale = (1 - excess / over["ramp_m_s"]).clamp(0, 1)
        valid = active & course.launched & (course.launch_speed > 0)
        direct = self.air & valid & j.touchdown & course.crossed & (rear >= course.width)
        contact = getattr(j, "wheel_contact", j.left | j.right)
        clear = valid & ~course.crossed & ~contact & (gap.amin(1) > 0)
        self.air.copy_(clear & (course.confirmed | (self.air & ~j.departing)))
        progress = torch.minimum(rear, self.start_rear + (x - self.start_x))
        fraction = (progress / course.width).clamp(0, 1)
        # Pay only new progress, including the final airborne interval on a
        # clean touchdown. Recovery by rolling up the lip earns no air credit.
        gain = torch.where(self.air | direct, (fraction - self.best).relu(), 0.)
        self.best.add_(gain)
        j.terms["travel"] += cfg["range_bonus"] * scale * gain / env.step_dt

        # Wait for the existing stable-landing test before paying this once.
        safe = active & course.crossed & (rear >= course.width)
        self.direct.copy_(safe & (direct | (self.direct & ~j.departing)))
        j.terms["landing"] += cfg["clean_landing_bonus"] * scale * (self.direct & landed) / env.step_dt
        self.direct.masked_fill_(landed, False)
