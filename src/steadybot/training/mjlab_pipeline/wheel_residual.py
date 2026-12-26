"""Training-only differential drive reference for mountain ReachPoint."""

from .hardware import RADIUS, TORQUE
import torch

from .jump_mix import REACH, FOLLOW, DRIVE, MANEUVER, JUMP, MOVING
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
        self.climb_cfg = u.get("climb_assist")
        self.mixed = u.get("focus") == "jump_mix"
        self.direct = u["wheel"].get("mode") == "torque"
        self.limit = u["wheel"].get("limit_rad_s")
        self.track = HALF_TRACKS[u["geometry"]]
        self.solo = torch.arange(len(j.xyz), device=j.xyz.device) % 4 == 3
        self.scale = j.xyz.new_zeros(3)
        self.strength = j.xyz.new_zeros(len(j.xyz))
        self.phase = self.strength.long()
        self.teacher = torch.zeros_like(j.xyz[:, :2])
        self.policy = torch.zeros_like(self.teacher)
        self.final = torch.zeros_like(self.teacher)
        self.jump_strength = torch.zeros_like(self.strength)
        self.prelaunch = u.get("moving_jump_reward", {}).get("prelaunch")
        self.launch_scale = j.xyz.new_zeros(())
        phases = u.get("jump_wheel_gains")
        self.jump_gains = None if not phases else j.xyz.new_tensor([
            phases[name] for name in ("balance", "preload", "thrust", "flight", "touch", "recover")
        ])
        self.loss = 0.0
        self.boost = None if self.direct else self.cfg.get("boost")
        self.boost_scale = j.xyz.new_zeros(())
        self.feedback = j.xyz.new_zeros((len(j.xyz), 5))
        self.extra = torch.zeros_like(self.teacher)
        self.legs = None
        if "leg_assist" in u:
            from .leg_residual import LegGuide
            self.legs = LegGuide(j)
        self.climb = None
        if not self.direct and "climb_assist" in u and self.legs is not None:
            from .climb_assist import ClimbAssist
            self.climb = ClimbAssist(j)

    def schedule(self, update):
        if self.legs is not None:
            self.legs.schedule(update)
        if self.boost:
            self.boost_scale.fill_(ramp(dict(self.cfg, full=self.boost["full"], peak=1.), update))
        if self.prelaunch:
            self.launch_scale.fill_(ramp(self.prelaunch, update))
        self.update = update
        self.peak = ramp(self.cfg, update)
        for i, key in enumerate(("turn", "drive", "brake")):
            self.scale[i] = self.peak * self.cfg[key]

    def prepare(self, packet, dt):
        if self.legs is not None:
            self.legs.prepare(packet, dt)
        if self.climb is not None:
            self.climb.observe(packet, self.limit, dt)
        if self.boost:
            # Measured L/R wheel speeds and body gyro, from universal.pack.
            self.feedback[:, :2].copy_(packet[:, 43:48:3])
            self.feedback[:, 2:].copy_(packet[:, 3:6])

    def correct(self, enabled, brake, speed, yaw, delta):
        # Separate common and differential commands so extra forward drive
        # preserves steering and steering preserves the balancing component.
        cfg = self.boost
        left, right, gx, gy, gz = self.feedback.unbind(1)
        stable = (2 - torch.hypot(gx, gy) * (2 / cfg["rate_rad_s"])).clamp(0, 1)
        if self.legs is not None:
            stable *= (2 - self.legs.tilt.norm(dim=1) * (2 / cfg["tilt_rad"])).clamp(0, 1)
        gain = self.boost_scale * stable * (enabled & ~brake)
        unit = RADIUS * self.limit
        common = self.final.mean(1)
        diff = (self.final[:, 1] - self.final[:, 0]) * .5
        # Only intervene below target speed. Taper near zero demand and when
        # encoders already indicate sufficient speed (including wheel spin).
        need = ((speed - .0375 * (left + right)) / speed.clamp_min(.2)).clamp(0, 1)
        forward = (cfg["forward"] * speed / unit - common).relu()
        forward *= need * (speed / .20).clamp(0, 1)
        if self.climb is not None:
            forward *= 1 - self.climb.prepare_weight
        sign = yaw.sign()
        slow_turn = ((yaw.abs() - sign * gz) / yaw.abs().clamp_min(.4)).clamp(0, 1)
        steering = (cfg["steering"] * delta.abs() / unit - sign * diff).relu()
        steering *= slow_turn * sign * (yaw.abs() / .6).clamp_max(1)
        # Limit the combined correction while preserving its direction.
        cap = cfg["max_added_rad_s"] / self.limit
        scale = gain * cap / (forward + steering.abs()).clamp_min(cap)
        change = torch.stack((forward - steering, forward + steering), 1) * scale[:, None]
        corrected = (self.final + change.nan_to_num()).clamp(-1, 1)
        self.extra.copy_(corrected - self.final)
        self.final.copy_(corrected)

    def stabilize_jump(self, j, action, solo, factor, robot, *, allow_launch=False):
        """Blend only common wheel torque. Keep steering and the PPO sample intact."""
        active = ((j.task == JUMP) | (j.task == MOVING)) & ~solo & (j.xyz[:, 2] > .5)
        strength = active.float() * factor
        gain = self.jump_gains[j.phase.long()]
        reference = (gain * (2 * robot.projected_gravity_b[:, 0]
                             + .18 * robot.root_link_ang_vel_b[:, 1])).clamp(-.8, .8)
        pair = action[:, 2::4]
        common = pair.mean(1)
        room = 1 - .5 * (pair[:, 0] - pair[:, 1]).abs()
        if allow_launch and self.prelaunch:
            # Add common torque only on a loaded, forward-facing uphill approach.
            speed = j.xyz[:, :2].norm(dim=1)
            ready = (active & (j.task == MOVING) & ((j.phase == 1) | (j.phase == 2))
                     & j.support.all(1) & (j.xyz[:, 0] > .7 * speed)
                     & (j.mix.terrain.along < speed) & (j.mix.terrain.slip_time.amax(1) < .15))
            boost = self.launch_scale * j.mix.uphill_grade * ready
            # Avoid pulling back an already stronger policy command.
            base = torch.lerp(common, reference, strength)
            desired = torch.maximum(base, reference + self.prelaunch["torque_fraction"])
            strength = torch.maximum(strength, boost)
            combined = torch.lerp(base, desired, boost)
            reference = common + (combined - common) / strength.clamp_min(1e-6)
        target = reference.clamp(-room, room)
        delta = (target - common)[:, None]
        enabled = (strength > 0)[:, None]
        self.jump_strength.copy_(strength)
        self.teacher.copy_(torch.where(enabled, pair + delta, self.teacher))
        self.strength.copy_(torch.where(active, strength, self.strength))
        self.final.copy_(torch.where(enabled, pair + strength[:, None] * delta, self.final))
        pair.copy_(torch.where(enabled, self.final.clamp(-1, 1), pair))

    def apply(self, j, action, off):
        if self.direct:
            # Training-only gravity compensation in normalized torque units.
            # Add the same amount to both wheels so steering stays unchanged.
            if hasattr(j, "uphill_active"):
                self.policy.copy_(action[:, 2::4])
                goal = (j.task == REACH) | (j.task == FOLLOW)
                eligible = (j.task == REACH) & (j.mix.distance > .7)
                if self.mixed:
                    eligible = (((goal & (j.mix.distance > .7)) | (j.task == DRIVE) | (j.task == MANEUVER))
                                & (j.phase == 0) & ~j.mix.brake & (j.xyz[:, 0] > j.xyz[:, 1].abs()))
                enabled = (j.uphill_active & j.support.all(1) & eligible
                           & ~self.solo & (j.yaw_rate.abs() < .6)
                           & (not (off or j.manual)))
                load = .5 * j.body_mass * 9.81 * RADIUS * j.uphill_grade.deg2rad().sin().relu()
                common = self.policy.mean(1)
                terrain = j.mix.terrain
                need = (1 - terrain.along / .5).clamp(0, 1)
                grade = (j.uphill_grade / 12).clamp(0, 1)
                slip = (terrain.slip_time.amax(1) / .12).clamp(0, 1)
                stable = (1 - j.pitch_rate.abs() / 1.5).clamp(0, 1)
                stable *= (1 - j.pitch_sine.abs() / .22).clamp(0, 1)
                ready = ((j.com_offset + .005) / .015).clamp(0, 1)
                if self.legs is not None and self.climb_cfg:
                    from .climb_assist import shape_climb_legs
                    activity = enabled * grade * need * stable
                    shape_climb_legs(self.legs, activity, activity * (1 - ready), self.climb_cfg)
                delay = torch.maximum(terrain.climb_delay, terrain.rollback_time)
                boost = ((delay - .08) / .42).clamp(0, 1) * ready
                # Add a small launch reserve, then ramp up only after weight transfer.
                base = 1.15 * load / TORQUE[2]
                goal = base + grade * (.075 + .85 * boost)
                goal = torch.lerp(goal, .8 * base, slip)
                room = (1 - self.policy.amax(1)).clamp_min(0)
                change = torch.minimum((goal - common).relu(), room)
                self.strength.copy_(self.scale[0] * enabled * stable * need * (change > 0))
                self.teacher.copy_(self.policy + change[:, None])
                self.final.copy_(self.policy + (change * self.strength)[:, None])
                action[:, 2::4].copy_(self.final)
            if self.legs is not None:
                mask = (j.task == REACH) & ~self.solo & (not (off or j.manual))
                if self.mixed:
                    mask = activity if hasattr(j, "uphill_active") else torch.zeros_like(j.task)
                self.legs.apply(action, mask)
            return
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
        enabled = (j.task == REACH) & ~self.solo & (not (off or j.manual))
        if self.climb is not None:
            speed = self.climb.coordinate(self.legs, speed, enabled & ~brake & ~turn, self.scale[1])
        pair = torch.stack((speed - delta, speed + delta), 1)
        self.teacher.copy_((pair / (RADIUS * self.limit)).clamp(-1, 1))
        self.strength.copy_(torch.where(enabled, self.scale[self.phase], 0.0))
        if self.legs is not None:
            self.legs.apply(action, enabled)
        self.policy.copy_(action[:, 2::4])
        self.final.copy_(torch.lerp(self.policy, self.teacher, self.strength[:, None]))
        if self.boost:
            self.correct(enabled, brake, speed, yaw, delta)
        action[:, 2::4].copy_(self.final)

    def snapshot(self, ids):
        commands = torch.cat((self.policy[ids], self.teacher[ids], self.final[ids]), 1)
        return torch.cat((commands * self.limit, self.strength[ids, None],
                          self.phase[ids, None], self.solo[ids, None],
                          commands.new_tensor([self.update, self.loss]).expand(len(ids), -1)), 1)
