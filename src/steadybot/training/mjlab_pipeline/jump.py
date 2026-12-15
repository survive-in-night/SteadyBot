"""Independent planar and vertical commands for the centre-mounted MIT robot."""

import math

import torch
from .world_rng import uniform_batch

TERMS = ("height", "takeoff", "apex", "landing", "level", "travel", "effort", "failure")


def stance_angles(link_m, height):
    # Equal links, wheel radius 75 mm and hip 50 mm above the base origin.
    hip = math.acos((height - 0.025) / (2 * link_m)) - math.radians(50)
    return hip, -2 * hip


def centered_spec(link_m=0.1):
    from .robot import get_steadybot_spec

    spec = get_steadybot_spec()
    for side in ("left", "right"):
        spec.body(side + "_hip_roll_carrier").pos[2] = 0.05
        if link_m != 0.1:
            for part in ("upper", "lower"):
                body = spec.body(f"{side}_{part}_leg")
                body.ipos[2] = -link_m / 2
                # Fixed mass, lengthwise stretch: only transverse moments change.
                body.inertia[:2] += body.mass * (link_m**2 - 0.1**2) / 12
                spec.geom(f"{side}_{part}_link_geom").fromto[5] = -link_m
            spec.body(side + "_lower_leg").pos[2] = -link_m
            spec.body(side + "_wheel").pos[2] = -link_m
    spec.body("base").pos[2] = {0.1: 0.15356, 0.12: 0.17927, 0.14: 0.215}[link_m]
    return spec


def bound_xyz(xyz):
    xy = xyz[..., :2]
    xy = xy / xy.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.cat((xy, xyz[..., 2:3].clamp(0, 1)), -1)


def command(env):
    if hasattr(env, "jump"):
        return env.jump.xyz
    return torch.zeros((env.num_envs, 3), device=env.device)


def reward(env, key):
    return env.jump.terms[key]


def configure(cfg, agent):
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg

    if not cfg.actions["torque"].mit_mode:
        raise ValueError("Jump requires MIT actuators")
    robot = cfg.scene.entities["robot"]
    from functools import partial

    params = cfg.commands["motion"].scenario_program["jump"]
    robot.spec_fn = partial(centered_spec, params.get("link_m", 0.1))
    robot.init_state.pos = (0.0, 0.0, params["heights_m"][1])
    if params.get("link_m") == 0.14:
        hip, knee = stance_angles(0.14, params["heights_m"][1])
        for side in ("left", "right"):
            robot.init_state.joint_pos[side + "_hip_joint"] = hip
            robot.init_state.joint_pos[side + "_knee_joint"] = knee
    cfg.terminations["collapse"].params["threshold_m"] = 0.025
    agent.actor.class_name = (
        "steadybot.training.mjlab_pipeline.transformer:SpatialPursuitTransformer"
    )
    for group in cfg.observations.values():
        group.terms["encoder_forward_speed"].params["forward_sign"] = 1.0
        group.terms["travel_direction_xyz"] = ObservationTermCfg(func=command)
    cfg.rewards = {
        k: RewardTermCfg(func=reward, weight=1.0, params={"key": k}) for k in TERMS
    }


def targets(z, cfg):
    low, normal, high = cfg["heights_m"]
    lo, hi = cfg["peak_m"]
    height = (
        low
        + (normal - low) * (z / 0.2).clamp(0, 1)
        + (high - normal) * ((z - 0.2) / 0.3).clamp(0, 1)
    )
    return height, torch.where(z > 0.5, lo + (hi - lo) * (2 * z - 1), 0.0)


class Jump:
    def __init__(self, env, cfg):
        self.cfg = cfg
        self.level = 1
        self.step = 0
        self.xyz = torch.zeros((env.num_envs, 3), device=env.device)
        zero = self.xyz[:, 0]
        self.terms = {key: torch.zeros_like(zero) for key in TERMS}
        self.buffers = "age phase stable flight peak start prev vz deadline air attempts wins impact".split()
        for key in self.buffers:
            setattr(self, key, torch.zeros_like(zero))
        self.success = zero.bool()
        self.commanded = self.xyz.clone()
        self.interval = round(cfg.get("z_interval_s", 0) / env.step_dt)
        self.ticks = torch.zeros_like(zero, dtype=torch.long)
        self.applied_slot = self.ticks.clone()
        if self.interval and hasattr(env, "max_episode_length"):
            slots = env.max_episode_length // self.interval + 1
            self.samples = zero.new_zeros((env.num_envs, slots, 2))
        self.counts = zero.new_zeros(3)
        self.episodes = zero.new_zeros(())
        self.base = env.sim.mj_model.body("robot/base").id
        self.manual = False
        self.wheels = [
            env.sim.mj_model.geom("robot/" + s + "_wheel_geom").id
            for s in ("left", "right")
        ]
        self.support = torch.zeros_like(self.xyz[:, :2], dtype=torch.bool)
        self.total = zero.new_zeros(3)

    def reset(self, env, ids):
        self.episodes += len(ids)
        self.ticks[ids] = self.applied_slot[ids] = 0
        if self.interval:
            # Generate independent draws at reset, without a GPU sync on every tick.
            self.samples[ids] = uniform_batch(
                env,
                ids,
                env.steadybot_episode_counters[ids],
                8150,
                0.0,
                1.0,
                tuple(self.samples.shape[1:]),
            )
        for key in self.buffers:
            getattr(self, key)[ids] = 0
        self.support[ids] = False
        self.success[ids] = False

        def draw(i):
            return uniform_batch(
                env, ids, env.steadybot_episode_counters[ids], 8100 + i, 0.0, 1.0
            )

        u = draw(0)
        z = torch.full_like(u, 0.2)
        if self.level >= 2:
            z = torch.where(u < 0.35, 0.5 * draw(1), z)
        if self.level >= 3:
            z = torch.where(
                u > 0.55, 0.51 + (0.14 if self.level == 3 else 0.49) * draw(2), z
            )
        angle = draw(3) * 6.283185
        speed = (
            draw(4)
            * 0.65
            * ((u >= 0.35) & (u < 0.47) | ((z > 0.5) & (self.level == 5)))
        )
        self.commanded[ids] = torch.stack(
            (angle.cos() * speed, angle.sin() * speed, z), 1
        )
        self.xyz[ids] = self.xyz.new_tensor([0.0, 0.0, 0.2])

    def refresh_z(self):
        slot = (self.ticks // self.interval).clamp_max(self.samples.size(1) - 1)
        u, value = (
            self.samples.gather(1, slot[:, None, None].expand(-1, 1, 2))
            .squeeze(1)
            .unbind(1)
        )
        z = torch.where(u < 0.35, 0.5 * value, 0.2)
        if self.level >= 3:
            can_jump = (self.commanded[:, :2].abs().sum(1) == 0) | (self.level == 5)
            z = torch.where(
                (u > 0.55) & can_jump,
                0.51 + (0.14 if self.level == 3 else 0.49) * value,
                z,
            )
        # Avoid two successive neutral holds. Complete an active jump before
        # switching its target, including the stable landing interval.
        previous = self.commanded[:, 2]
        z = torch.where(
            (previous - z).abs() < 0.001,
            torch.where(previous < 0.25, 0.3 + 0.2 * value, 0.2 * value),
            z,
        )
        due = slot > self.applied_slot
        change = due & (self.phase == 0)
        self.commanded[:, 2] = torch.where(change, z, previous)
        self.applied_slot = torch.where(change, slot, self.applied_slot)

    def update(self, env):
        from .scenario_runtime import contact_count

        d = env.scene["robot"].data
        dt = env.step_dt
        self.age += dt
        if not self.manual:
            self.ticks += 1
            if self.interval and self.level >= 2:
                self.refresh_z()
            self.xyz = torch.where((self.age > 0.5)[:, None], self.commanded, self.xyz)
        z = self.xyz[:, 2]
        self.height, self.goal = targets(z, self.cfg)
        self.actual = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        com = env.sim.data.subtree_com[:, self.base, 2].clone()
        self.vz = torch.where(self.age > dt, (com - self.prev) / dt, 0.0)
        self.prev.copy_(com)
        self.left = contact_count(env, ("left_wheel_geom",), ("floor",)) > 0
        self.right = contact_count(env, ("right_wheel_geom",), ("floor",)) > 0
        # Solver contacts flicker on the 2 ms substeps. Keep an established
        # support until the actual cylinder clears the flat floor by 2 mm.
        sim = env.sim.data
        axis = (
            sim.geom_xmat[:, self.wheels].reshape(-1, 2, 9)[:, :, 8].abs().clamp_max(1)
        )
        bottom = (
            sim.geom_xpos[:, self.wheels, 2]
            - 0.075 * (1 - axis.square()).sqrt()
            - 0.018 * axis
        )
        gap = bottom - env.scene.env_origins[:, 2:3]
        self.support = torch.stack((self.left, self.right), 1) | (
            self.support & (gap <= 0.002)
        )
        both = self.support.all(1)
        clear = ~(self.left | self.right) & (gap > 0.002).all(1)
        gravity = d.projected_gravity_b
        fall = (gravity[:, 2] > -0.55) | (self.actual < 0.087)
        upright = gravity[:, 2] < -0.94
        still = both & upright & (self.vz.abs() < 0.18)
        self.stable = torch.where(still, self.stable + dt, 0.0)
        settled = self.stable >= self.cfg["settle_s"] - 1e-5
        # 0 posture, 1 preload, 2 push, 3 airborne, 4 absorb and rearm.
        want = z > 0.5
        begin = want & settled & (self.phase == 0) & (self.age > 0.5)
        self.start = torch.where(begin, com, self.start)
        self.impact = torch.where(begin, 0.0, self.impact)
        self.peak = torch.where(begin, 0.0, self.peak)
        self.flight = torch.where(begin, 0.0, self.flight)
        self.deadline = torch.where(begin, self.age + 0.24, self.deadline)
        self.phase = torch.where(begin, 1.0, self.phase)
        self.phase = torch.where(~want & (self.phase <= 2), 0.0, self.phase)
        self.phase = torch.where(
            (self.phase == 1) & (self.age >= self.deadline), 2.0, self.phase
        )
        push = self.phase == 2
        self.air = torch.where(clear & (push | (self.phase == 3)), self.air + dt, 0.0)
        launch = push & (self.air >= 0.039) & (self.vz > 0.04) & upright
        miss = push & ~launch & (self.age > self.deadline + 0.55)
        self.phase = torch.where(launch, 3.0, self.phase)
        flying = self.phase == 3
        self.peak = torch.where(
            flying, torch.maximum(self.peak, com - self.start), self.peak
        )
        self.flight = torch.where(flying, self.flight + dt, self.flight)
        touch = flying & (self.left | self.right)
        self.impact = torch.where(flying & clear, (-self.vz).clamp_min(0), self.impact)
        self.phase = torch.where(touch, 4.0, self.phase)
        self.stable = torch.where(touch | launch | miss, 0.0, self.stable)
        landed = (self.phase == 4) & settled & ~touch
        self.phase = torch.where(landed | miss, 0.0, self.phase)
        good = (
            landed
            & want
            & ((self.peak - self.goal).abs() < 0.015 + 0.25 * self.goal)
            & (self.peak > 0.006)
        )
        self.attempts += begin.float()
        self.wins += good.float()
        self.height = torch.where(
            self.phase == 1, self.cfg["heights_m"][0], self.height
        )
        self.height = torch.where(
            (self.phase == 4) | (want & (self.phase == 0)),
            self.cfg["heights_m"][1],
            self.height,
        )
        err = self.actual - self.height
        yaw = d.heading_w
        vx, vy = d.root_link_lin_vel_w[:, :2].unbind(1)
        dx = vx * yaw.cos() + vy * yaw.sin() - self.xyz[:, 0]
        dy = vy * yaw.cos() - vx * yaw.sin() - self.xyz[:, 1]
        tracking = dx.square() + dy.square()
        self.success = torch.where(
            want, good, settled & (err.abs() < 0.015) & (tracking < 0.06)
        )
        self.fall = fall
        action = env.action_manager.action
        torque = env.action_manager.get_term("torque")._delivered_torque
        self.terms = dict(
            height=2.0 * torch.exp(-(err / 0.022).square()) * ~flying,
            takeoff=push * 2.0 * self.vz.clamp(0, 1.5)
            + (launch.float() * 0.25 - miss.float() * 0.3) / dt,
            apex=touch.float()
            * torch.exp(-((self.peak - self.goal) / 0.03).square())
            / dt,
            landing=landed.float()
            * (0.5 + good.float())
            / (dt * (1 + self.impact.square())),
            level=1.0 - 6 * gravity[:, 1].square() - 2 * gravity[:, 0].square(),
            travel=torch.exp(-tracking / 0.16),
            effort=-0.01 * torque.square().mean(1)
            - 0.04 * (action - env.action_manager.prev_action).square().mean(1),
            failure=-fall.float() * 5 / dt,
        )
        for k in TERMS[:-1]:
            self.terms[k] = self.terms[k].masked_fill(fall, 0.0)
        events = torch.stack((good.sum(), begin.sum(), fall.sum()))
        self.counts += events
        self.total += events
        self.step += 1
        if not self.manual and self.step % 480 == 0 and self.level < 5:
            relevant = (~want) & (self.age > 0.5)
            if self.level == 2:
                relevant &= z != 0.2
            score = (self.success & relevant).float().sum() / relevant.sum().clamp_min(
                1
            )
            if self.level >= 3:
                score = self.counts[0] / self.counts[1].clamp_min(1)
            if score.item() > {1: 0.35, 2: 0.20, 3: 0.12, 4: 0.12}[self.level]:
                self.level += 1
            self.counts.zero_()

        return fall
