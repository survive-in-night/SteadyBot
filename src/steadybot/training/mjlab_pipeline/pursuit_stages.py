"""Staged pursuit with bounded task rewards and per-episode success criteria."""

import math
import torch

from .follow_point import reach_speed_profile


def height_cost(height, goal):
    # Allow 1 cm of suspension travel. Bound the loss during falls.
    error = ((height - goal["height_target_m"]).abs() - .01).clamp_min(0)
    return goal["height_penalty"] * (error / .04).clamp_max(1).square()


def roll_alignment(gravity):
    # Project onto the body YZ plane to remove pitch from the balance score.
    lateral, down = gravity[:, 1], -gravity[:, 2]
    return (down * torch.rsqrt((lateral.square() + down.square()).clamp_min(1e-8))).clamp(0, 1)


def roll_cost(alignment, goal):
    neutral = math.cos(math.radians(4))
    span = neutral - math.cos(math.radians(20))
    return goal["roll_penalty"] * ((neutral - alignment) / span).clamp(0, 1)


def roll_reward_scale(roll_deg):
    """Linear segments at 4, 8, 12, 16 and 20 degrees, symmetric about zero."""
    x = (roll_deg.abs() - 4.) / 4.
    return (1. - .25 * x.clamp(0, 1) - .35 * (x - 1).clamp(0, 1)
            - .30 * (x - 2).clamp(0, 1) - .10 * (x - 3).clamp(0, 1)).clamp_min(0.)


def stopping_cost(distance, speed, yaw_rate, goal):
    """Penalize circling even if radial speed matches the approach command."""
    remaining = (distance - goal["radius_m"]).clamp_min(0.)
    span = goal["braking_radius_m"] - goal["radius_m"]
    proximity = ((goal["braking_radius_m"] - distance) / span).clamp(0, 1)
    # Allow steering and forward travel on approach. At the boundary both
    # allowances equal the actual limits used by the continuous hold timer.
    allowed_speed = goal["max_speed_m_s"] + .8 * remaining
    allowed_yaw = goal["max_yaw_rate_rad_s"] + 1.05 * (1 - proximity)
    excess_speed = ((speed - allowed_speed) / .4).clamp(0, 1)
    excess_yaw = ((yaw_rate.abs() - allowed_yaw) / 2.5).clamp(0, 1)
    return goal.get("stopping_multiplier", 1.) * proximity * (.35 * excess_speed + .65 * excess_yaw)


def alignment_cost(error, velocity, bearing, distance, goal):
    """Return heading and orbit costs in reward units per second."""
    # Orientation is undefined at the target. Fade both costs over the last
    # 15 cm outside the goal and allow wider steering on distant approaches.
    fade = ((distance - goal["radius_m"]) / .15).clamp(0, 1)
    near = ((1.5 - distance) / .5).clamp(0, 1)
    heading = goal.get("heading_penalty", 0.) * (1 - bearing.cos()) * (.2 + .8 * near)
    # Project actual world velocity onto the tangent, not the robot's local Y.
    # A robot driving nose-first around a circle has zero local lateral speed.
    unit = error / distance.clamp_min(1e-6)[:, None]
    tangent = (unit[:, 0] * velocity[:, 1] - unit[:, 1] * velocity[:, 0]).abs()
    closing = (unit * velocity).sum(dim=1)
    orbit = goal.get("orbit_penalty", 0.) * near * (tangent / .5).clamp(max=1)
    orbit = orbit * (1 - closing / .2).clamp(0, 1)
    return fade * heading, fade * orbit


def leg_posture_cost(roll_deg, commanded_yaw, recovery_time, settings):
    release = torch.maximum(commanded_yaw.abs().clamp(0, 1),
                            (recovery_time / .3).clamp(0, 1))
    span = settings["maneuver_deg"] - settings["neutral_deg"]
    excess = ((roll_deg.abs() - settings["neutral_deg"]) / span - release).clamp(0, 1)
    return settings["weight"] * excess.square()


class PursuitStages:
    def __init__(self, env, weights, posture=None, vary_early_routes=False, adaptive_reach=False, far_speed_reward_boost=0.):
        self.vary_early_routes = vary_early_routes
        self.posture = posture
        self.recovery_time = torch.zeros_like(env.episode_length_buf, dtype=torch.float)
        if posture:
            self.roll_ids, _ = env.scene['robot'].find_joints(('left_hip_roll_joint','right_hip_roll_joint'), preserve_order=True)
        self.level = 1
        self.window = [0, 0, 0]
        self.streak = 0
        self.stage = torch.ones_like(env.episode_length_buf)
        self.good = torch.zeros_like(self.stage)
        self.was_inside = torch.zeros_like(self.stage, dtype=torch.bool)
        self.samples = torch.zeros_like(self.stage)
        self.previous_angle = torch.zeros_like(self.stage, dtype=torch.float)
        self.weights = {
            name: torch.tensor(values, device=env.device)
            for name, values in weights.items()
        }
        self.history = torch.zeros(
            (round(0.3 / env.step_dt), env.num_envs), device=env.device
        )
        self.index = 0
        self.adaptive_reach = adaptive_reach
        self.far_speed_reward_boost = far_speed_reward_boost
        if adaptive_reach:
            self.start_distance = torch.zeros_like(self.previous_angle)
            self.best_distance = torch.zeros_like(self.previous_angle)
            self.best_hold = torch.zeros_like(self.good)
            self.useful_start = torch.zeros_like(self.good, dtype=torch.bool)
            self.mix = self.pending_mix = self.start_rate = 0.
            self.mastery_window = [0, 0]
            if adaptive_reach in ('hold_v3', 'return_v4'):
                self.previous_motion = torch.zeros_like(self.previous_angle)

    def _apply_stall_cost(self, distance, active, correcting, dt, rate):
        # A full window outside the goal is required. This also invalidates
        # stale ring entries on partial resets without clearing the entire ring.
        if not hasattr(self, "stall_steps"):
            self.distance_ring = distance.new_zeros((max(1, round(.5 / dt)), len(distance)))
            self.ring_index = 0
            self.near_steps = torch.zeros_like(self.stage)
            self.stall_steps = torch.zeros_like(self.stage)
            self.correction_steps = torch.zeros_like(self.stage)
        slot = self.distance_ring[self.ring_index]
        self.near_steps = torch.where(active, self.near_steps + 1, 0)
        ready = self.near_steps > len(self.distance_ring)
        self.progress_window = torch.where(ready, slot - distance, 0.)
        slot.copy_(distance)
        self.ring_index = (self.ring_index + 1) % len(self.distance_ring)
        stalled = ready & (self.progress_window < .01 - 1e-6)
        # Allow 1.5 s of steering/braking per uninterrupted lack of progress.
        # Alternating steering and coasting must not replenish the allowance.
        self.correction_steps = torch.where(stalled, self.correction_steps + correcting.long(), 0)
        correcting = correcting & (self.correction_steps <= round(1.5 / dt))
        self.stall_steps = torch.where(stalled, self.stall_steps + (~correcting).long(), 0)
        ramp = (self.stall_steps * dt).clamp(max=1.)
        total = sum(self.groups.values())
        cost = torch.where(ramp >= 1., torch.maximum(rate * ramp, total + .05), rate * ramp)
        self.stall_cost = torch.where(stalled & ~correcting, cost, 0.)
        self.groups["pursuit"] -= self.stall_cost

    def assign(self, env, ids, path, sample, orientations):
        level = self.level if env.cfg.auto_reset else 4
        if hasattr(env, "land_region"):
            stage = env.land_region[ids] + 1
        else:
            prior = (sample(1710, 0, 1) * (level - 1)).long() + 1
            replay = (
                (sample(1711, 0, 1) < 0.20)
                if env.cfg.auto_reset
                else torch.zeros_like(ids, dtype=torch.bool)
            )
            stage = torch.where(replay, prior, level)
        self.stage[ids] = stage
        self.good[ids] = self.samples[ids] = 0
        self.was_inside[ids] = False
        if hasattr(self, "stall_steps"):
            self.correction_steps[ids] = self.stall_steps[ids] = self.near_steps[ids] = 0
            self.previous_planar_speed[ids] = 0
            self.stall_cost[ids] = self.progress_window[ids] = 0
        self.previous_angle[ids] = 0
        self.history[:, ids] = 0
        self.recovery_time[ids] = 0
        # World-space trajectories originate at the yaw written by the reset event.
        w, x, y, z = orientations.unbind(1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self.adaptive_reach:
            offset = path.spawn_offset[ids]
            self.best_distance[ids] = self.start_distance[ids] = offset.norm(dim=1)
            relative = torch.atan2(offset[:, 1], offset[:, 0]) - yaw
            self.previous_angle[ids] = torch.atan2(relative.sin(), relative.cos()).abs()
            if self.adaptive_reach in ('hold_v3', 'return_v4'):
                self.previous_motion[ids] = 0
            self.best_hold[ids] = 0
            self.useful_start[ids] = False
        if hasattr(env, "land_region") and env.cfg.auto_reset and path.stationary:
            return
        m = path.maneuvers[ids]
        m[:, 6] = yaw + torch.where(stage <= 2, 0.0, m[:, 6])
        m[:, 3] = torch.where(
            stage == 1,
            sample(1712, 0.10, 0.35),
            torch.where(stage == 2, sample(1712, 0.20, 0.40), m[:, 3]),
        )
        m[:, 4] = torch.where(
            stage <= 2,
            m[:, 3],
            torch.where(stage == 3, sample(1713, 0.45, 0.65), m[:, 4]),
        )
        signed = m[:, 7].sign()
        m[:, 7] = torch.where(
            stage == 1,
            0.0,
            torch.where(
                stage == 2,
                signed * sample(1714, math.pi / 12, math.pi / 2),
                torch.where(
                    stage == 3, signed * sample(1714, math.pi / 4, math.pi), m[:, 7]
                ),
            ),
        )
        if self.vary_early_routes:
            early = stage <= 2
            # Keep approach routes in front during the introductory lessons.
            spread = torch.where(stage == 1, math.pi / 6, math.pi / 3)
            m[:, 6] += torch.where(early, sample(1720, -1, 1) * spread, 0.)
            m[:, 4] += torch.where(early, sample(1721, 0., .12), 0.)
            bend = sample(1722, -math.pi / 6, math.pi / 6)
            m[:, 7] = torch.where((stage == 1) & (sample(1723, 0, 1) > .25), bend, m[:, 7])
            m[:, 0] = torch.where(early, sample(1724, 7., 14.), m[:, 0])
        path.maneuvers[ids] = m

    def update(self, env, path, time):
        data = env.scene["robot"].data
        c, s = data.heading_w.cos(), data.heading_w.sin()
        x, y = path.error.unbind(1)
        bearing = torch.atan2(c * y - s * x, c * x + s * y)
        vx, vy = path.velocity.unbind(1)
        radius = path.distance
        active = (time > 3) & (time < path.end_time - 5)
        speed = data.root_link_lin_vel_b[:, 0]
        self.speed = speed
        self.history[self.index].copy_(speed)
        self.index = (self.index + 1) % len(self.history)
        reverse = ((-self.history.mean(0) - 0.05) / 0.25).clamp(0, 1)
        commanded = path.command[:, 0]
        tracking = (speed - commanded).abs()
        angle = bearing.abs()
        turn = ((self.previous_angle - angle) / env.step_dt).clamp(-1, 1)
        self.previous_angle.copy_(angle)
        close = ((radius - 0.2) / 0.8).clamp(0, 1)
        approach = (path.approach_speed / 0.6).clamp(-1, 1) * close
        toward_yaw = data.root_link_ang_vel_b[:, 2] * bearing.sign()
        turning = turn.clamp_min(0) * (angle > 0.2) * (toward_yaw > 0.05)
        far = radius >= 1
        credit = torch.where(far, torch.maximum(approach.clamp_min(0), turning), 1.0)
        stationary = getattr(path, "stationary", None)
        alignment = (roll_alignment(data.projected_gravity_b)
                     if stationary and "roll_penalty" in stationary
                     else (-data.projected_gravity_b[:, 2]).clamp(0, 1))
        balance = 2 * alignment.pow(8) - 1
        if self.posture:
            p = self.posture
            roll_deg = data.joint_pos[:, self.roll_ids].abs().amax(1).rad2deg()
            wrench = env.sim.data.xfrc_applied
            lateral_force = wrench[..., :2].abs().amax(dim=(1, 2))
            self.recovery_time = torch.where(lateral_force > .1, 0.6, (self.recovery_time - env.step_dt).clamp_min(0))
            posture_cost = leg_posture_cost(roll_deg, path.command[:, 2], self.recovery_time, p)
            if hasattr(env, "land_region"):
                from .mdp import support_height
                support_height(env)
                _, left, right = env.scene["robot"]._steadybot_support_bodies
                z = data.body_link_pos_w[..., 2]
                posture_cost *= 1 - .75 * ((z[:, left] - z[:, right]).abs() / .03).clamp_max(1)
            balance -= posture_cost
        movement = 2 * torch.exp(-(tracking / 0.20).square()) - 1 - reverse
        direction = torch.where(radius > 0.2, 0.5 * bearing.cos() + 0.5 * turn, 0.0)
        cost = radius.pow(4) / (radius.pow(4) + 16)
        pursuit = torch.exp(-radius / 0.4) + approach - cost
        jerk = (
            (env.action_manager.action - env.action_manager.prev_action)
            .square()
            .mean(1)
        )
        smoothness = -torch.tanh(jerk)
        if stationary:
            inside = radius <= stationary["radius_m"]
            planar_speed = data.root_link_lin_vel_w[:, :2].norm(dim=1)
            yaw_rate = data.root_link_ang_vel_b[:, 2].abs()
            # Keep the actual pre-reset measurements used by the timer. The
            # viewer samples the simulator after forward() and may see newer data.
            self.hold_speed = planar_speed
            self.hold_yaw = yaw_rate
            stopped = ((planar_speed <= stationary["max_speed_m_s"])
                       & (yaw_rate <= stationary["max_yaw_rate_rad_s"]))
            holding = inside & stopped & ~path.fallen
            self.good = torch.where(holding, self.good + 1, 0)
            success = self.good >= math.ceil(stationary["hold_s"] / env.step_dt)
            if self.adaptive_reach:
                threshold = math.ceil(stationary["hold_s"] / env.step_dt)
                gain = (self.best_distance - radius).clamp_min(0)
                # The episode minimum is reset at spawn. Check it before
                # updating so crossing the boundary again cannot earn entry.
                if "first_entry_bonus" in stationary:
                    entered = inside & ~path.fallen & (self.best_distance > stationary["radius_m"])
                self.best_distance = torch.minimum(self.best_distance, radius)
                new_hold = self.good > self.best_hold
                completed = success & (self.best_hold < threshold)
                self.best_hold = torch.maximum(self.best_hold, self.good)
                at_five = (time >= 5 - 1e-5) & (time < 5 + env.step_dt - 1e-5)
                upright = -data.projected_gravity_b[:, 2] > math.cos(math.radians(20))
                self.useful_start |= (at_five & upright & (self.start_distance - radius >= .5)) | (completed & (time <= 5))
                desired = .08 + .77 * ((radius - stationary["radius_m"]) / .8).clamp(0, 1)
                speed_match = 1 - 2 * ((path.approach_speed - desired).abs() / desired).clamp(max=1)
                progress_reward = (gain / (.4 * env.step_dt)).clamp(0, 1) - .8
                if self.adaptive_reach in ("progress_v2", "hold_v3"):
                    # Pay for newly covered metres. Fade the idle cost over the
                    # first 8 cm/s instead of subtracting it at cruising speed.
                    fresh_speed = gain / env.step_dt
                    idle = (1 - fresh_speed / .08).clamp(0, 1)
                    progress_reward = (fresh_speed / .85).clamp(max=1) - .8 * idle
                    speed_match = 1 - ((path.approach_speed - desired).abs() / desired)
                    speed_match = (speed_match - idle).clamp(-1, 1)
                if self.adaptive_reach == "return_v4":
                    desired = reach_speed_profile(radius, stationary["radius_m"]) * bearing.cos().clamp(0, 1)
                    radial = path.approach_speed
                    idle = (1 - radial.abs() / .015).clamp(0, 1)
                    progress_reward = (.5 * (gain / (.85 * env.step_dt)).clamp(0, 1)
                                       + .5 * (radial / .85).clamp(-1, 1) - .8 * idle)
                    ratio = radial / desired.clamp_min(.06)
                    speed_match = (1 - (ratio - 1).abs() - idle).clamp(-1, 1)
                    # Sustained outward travel misses a positive forward command.
                    outward = (-radial / .08).clamp(0, 1)
                    # Leaving buys additional upright time before termination.
                    # Charge that detour while it happens, only on the outward leg.
                    progress_reward = (progress_reward - .65 * outward).clamp(-1, 1)
                    speed_match = (speed_match - outward).clamp(-1, 1)
                # A reverse approach cannot earn forward-speed credit.
                speed_match = torch.minimum(speed_match, (speed / desired.clamp_min(.01)).clamp(-1, 1))
                brake_radius = stationary.get("braking_radius_m")
                if brake_radius is not None:
                    # Fade only positive speed tracking. Keep overspeed penalties
                    # and the independent credits for turning, braking and holding.
                    speed_gate = ((radius - brake_radius) / max(1. - brake_radius, .1)).clamp(0, 1)
                    speed_match = torch.where(speed_match > 0, speed_match * speed_gate, speed_match)
                movement = torch.where(inside, torch.where(stopped & new_hold, 1., -1.),
                                       torch.where(angle > math.pi / 2, turning - 1, speed_match))
                direction = torch.where(inside, 0., turn)
                if self.adaptive_reach == "return_v4" and brake_radius is not None:
                    # Near the goal a small sideways correction can change the
                    # bearing rapidly. Fade the turn term with the heading cost.
                    direction = direction * ((radius - stationary["radius_m"]) / .15).clamp(0, 1)
                pursuit = torch.where(inside, torch.where(new_hold, 1., -.8),
                                      progress_reward)
                if self.adaptive_reach in ("hold_v3", "return_v4"):
                    motion = planar_speed + .2 * yaw_rate
                    braking = ((self.previous_motion - motion) / env.step_dt).clamp(-1, 1)
                    if self.adaptive_reach == "return_v4":
                        near = ~inside & (radius <= (brake_radius or .35)) & (path.approach_speed > desired)
                        # Reward actual deceleration only while closing too fast.
                        movement = torch.where(near, torch.maximum(movement, braking), movement)
                        self.braking = (near | (inside & ~holding)) & (braking > .01)
                    self.previous_motion.copy_(motion)
                    hold_credit = new_hold.float()
                    movement = torch.where(inside, torch.where(holding, hold_credit, braking), movement)
                    pursuit = torch.where(inside, torch.where(holding, hold_credit, -.8), pursuit)
                delta = self.mix * self.weights["movement"][self.stage - 1]
                raw = dict(balance=balance, movement=movement, direction=direction,
                           pursuit=pursuit, smoothness=smoothness)
                self.groups = {name: self.weights[name][self.stage - 1] * value.clamp(-1, 1)
                               for name, value in raw.items()}
                self.groups["movement"] += delta * movement.clamp(-1, 1)
                scale = 1.
                if "roll_penalty" in stationary:
                    self.roll_cost_rate = roll_cost(alignment, stationary)
                    self.groups["balance"] -= self.roll_cost_rate
                    if stationary.get("roll_reward_gate"):
                        gx, gy, gz = data.projected_gravity_b.unbind(1)
                        self.body_roll_deg = torch.atan2(-gy, -gz).rad2deg()
                        self.body_pitch_deg = gx.clamp(-1, 1).asin().rad2deg()
                        self.roll_scale = scale = roll_reward_scale(self.body_roll_deg)
                if "level_bonus" in stationary:
                    # Roll only. Full credit up to 4 degrees, zero at 12.
                    lo, hi = math.cos(math.radians(12)), math.cos(math.radians(4))
                    level = ((roll_alignment(data.projected_gravity_b) - lo) / (hi - lo)).clamp(0, 1)
                    self.groups["balance"] += stationary["level_bonus"] * level * ~path.fallen
                if "height_penalty" in stationary:
                    height = data.root_link_pos_w[:, 2]
                    if hasattr(env, "land_region"):
                        from .mdp import support_height
                        height = support_height(env) + .075
                    self.groups["balance"] -= height_cost(height, stationary)
                if self.far_speed_reward_boost:
                    distance_gate = speed_gate if brake_radius is not None else ((radius - .35) / .65).clamp(0, 1)
                    closing = (path.approach_speed / .85).clamp(0, 1)
                    bonus = self.groups["movement"].clamp_min(0) * closing * distance_gate
                    self.groups["movement"] += self.far_speed_reward_boost * bonus
                self.groups["pursuit"] -= delta * pursuit
                # Gate credits before subtracting independent costs so even a
                # large simultaneous bonus cannot dilute an exit or orbit penalty.
                if stationary.get("roll_reward_gate"):
                    for name in ("movement", "pursuit"):
                        value = self.groups[name]
                        self.groups[name] = torch.where(value > 0, value * scale, value)
                self.groups["pursuit"] += completed.float() * scale / env.step_dt
                # Reward manager multiplies rates by the control timestep.
                if "first_entry_bonus" in stationary:
                    self.groups["pursuit"] += entered.float() * scale * (stationary["first_entry_bonus"] / env.step_dt)
                if "zone_reward_per_s" in stationary:
                    self.groups["pursuit"] += (inside & ~path.fallen).float() * scale * stationary["zone_reward_per_s"]
                if "zone_exit_penalty" in stationary:
                    # Crossing the boundary counts even before the hold timer starts.
                    exited = self.was_inside & ~inside
                    self.groups["pursuit"] -= exited.float() * (stationary["zone_exit_penalty"] / env.step_dt)
                    self.was_inside.copy_(inside)
                if "heading_penalty" in stationary or "orbit_penalty" in stationary:
                    heading, orbit = alignment_cost(
                        path.error, data.root_link_lin_vel_w[:, :2], bearing, radius, stationary
                    )
                    self.groups["direction"] -= heading
                    self.groups["movement"] -= orbit
                if "hold_bonus" in stationary:
                    # Reward each milestone once. Re-entering the circle cannot
                    # repeatedly collect the first few ticks of the hold.
                    fraction = (self.good / threshold).clamp(max=1)
                    self.groups["pursuit"] += stationary["hold_bonus"] * new_hold * (.5 + .5 * fraction) * scale
                if "braking_radius_m" in stationary:
                    # Keep this cost independent of the adaptive progress/speed mix.
                    self.groups["pursuit"] -= stopping_cost(radius, planar_speed, yaw_rate, stationary)
                    # Reward a controlled final approach, not time spent parked
                    # just outside the circle. Only new ground pays full credit.
                    remaining = radius - stationary["radius_m"]
                    proximity = (1 - remaining / .20).clamp(0, 1)
                    closing = (path.approach_speed / .04).clamp(0, 1)
                    fresh = (gain / (.04 * env.step_dt)).clamp(0, 1)
                    slow = (2 - planar_speed / stationary["max_speed_m_s"]).clamp(0, 1)
                    steady = (3 - yaw_rate / stationary["max_yaw_rate_rad_s"]).clamp(0, 1) * .5
                    facing = ((bearing.cos() - .5) * 2).clamp(0, 1)
                    credit = .25 * (closing + torch.minimum(closing, fresh))
                    if "fresh_approach_multiplier" in stationary:
                        credit *= 1 + (stationary["fresh_approach_multiplier"] - 1) * (gain > 0)
                    self.groups["pursuit"] += (~inside & ~path.fallen) * proximity * slow * steady * facing * credit * scale
                if "stall_penalty_per_s" in stationary:
                    active = ~inside & ~path.fallen
                    if not hasattr(self, "previous_planar_speed"):
                        self.previous_planar_speed = torch.zeros_like(planar_speed)
                    slowing = ((self.previous_planar_speed > stationary["max_speed_m_s"])
                               & (planar_speed < self.previous_planar_speed) & (path.approach_speed > 0))
                    self.previous_planar_speed.copy_(planar_speed)
                    correcting = (turning > 0) | slowing
                    self._apply_stall_cost(radius, active, correcting, env.step_dt, stationary["stall_penalty_per_s"])
                return success
            progress = (path.approach_speed / .4).clamp(-1, 1)
            credit = torch.where(inside, 1., torch.maximum(progress.clamp_min(0), turning))
            # Positive closing speed already measures progress. Compensate for
            # the shared positive-reward gate so this signal is counted once.
            outside_reward = torch.where(progress > 0, progress / credit.clamp_min(1e-6), progress - .2)
            pursuit = torch.where(inside, torch.where(stopped, 1., .15), outside_reward)
        raw = dict(
            balance=balance,
            movement=movement,
            direction=direction,
            pursuit=pursuit,
            smoothness=smoothness,
        )
        self.groups = {
            name: self.weights[name][self.stage - 1]
            * (value.clamp(-1, 0) + credit * value.clamp(0, 1))
            for name, value in raw.items()
        }
        if stationary:
            return success
        moving = path.velocity.norm(dim=1) > 0.05
        measure = torch.where(self.stage <= 2, active & moving, time > 0)
        good = torch.where(
            self.stage == 1,
            (speed - path.velocity.norm(dim=1)).abs() <= 0.12,
            torch.where(
                self.stage == 2,
                (angle < math.radians(25)) | (radius < 0.20),
                radius <= torch.where(self.stage == 3, 0.4, 0.2),
            ),
        )
        self.samples += measure
        self.good += good & measure
        threshold = torch.where(
            self.stage == 1, 0.80, torch.where(self.stage == 2, 0.75, 0.70)
        )
        end_ok = torch.where(
            self.stage == 1,
            data.root_link_lin_vel_w[:, :2].norm(dim=1) < 0.08,
            torch.where(
                self.stage == 2, True, radius <= torch.where(self.stage == 3, 0.4, 0.2)
            ),
        )
        return (self.samples > 0) & (self.good >= threshold * self.samples) & end_ok

    def record(self, env, ids):
        if self.adaptive_reach:
            ids = ids[env.episode_length_buf[ids] > 0]
            if hasattr(env, "land_region"):
                from .terrain import record
                record(self, env, ids)
            while len(ids):
                count = min(len(ids), 2048 - self.mastery_window[0])
                self.mastery_window[0] += count
                self.mastery_window[1] = self.mastery_window[1] + self.useful_start[ids[:count]].sum()
                ids = ids[count:]
                if self.mastery_window[0] == 2048:
                    self.start_rate = int(self.mastery_window[1]) / 2048
                    target = min(1., max(0., (self.start_rate - .4) / .4))
                    self.pending_mix += min(.1, max(-.1, target - self.pending_mix))
                    self.mastery_window = [0, 0]
            return
        ids = ids[(self.stage[ids] == self.level) & (env.episode_length_buf[ids] > 0)]
        if not len(ids):
            return
        outcomes = env.last_episode_outcome[ids]
        for batch in (
            outcomes[: 2048 - self.window[0]],
            outcomes[2048 - self.window[0] :],
        ):
            self.window[0] += len(batch)
            self.window[1] += int((batch == 1).sum())
            self.window[2] += int((batch == 4).sum())
            if self.window[0] == 2048:
                _, success, fall = self.window
                vote = (
                    1
                    if success >= 0.75 * 2048 and fall < 0.1 * 2048
                    else -1
                    if success < 0.35 * 2048
                    else 0
                )
                self.streak = self.streak + vote if vote * self.streak > 0 else vote
                self.window = [0, 0, 0]
                if abs(self.streak) >= 3:
                    old = self.level
                    self.level = min(4, max(1, self.level + vote))
                    self.streak = 0
                    if self.level != old:
                        break


def travel_direction_xyz(env, full_speed_distance_m):
    """Heading-relative planar travel command, in units of maximum speed."""
    path = getattr(env, "pursuit", None)
    if path is None or not hasattr(path, "error"):
        return torch.zeros((env.num_envs, 3), device=env.device)
    yaw = env.scene["robot"].data.heading_w
    x, y = path.error.unbind(1)
    local = torch.stack((yaw.cos()*x + yaw.sin()*y, yaw.cos()*y - yaw.sin()*x, torch.zeros_like(x)), 1)
    if path.stationary:
        radius = path.stationary["radius_m"]
        magnitude = ((path.distance - radius) / (full_speed_distance_m - radius)).clamp(0, 1)
        if "direction_exponent" in path.stationary:
            magnitude = magnitude.pow(path.stationary["direction_exponent"])
    else:
        # Moving targets have no stationary hold radius.
        magnitude = (path.distance / full_speed_distance_m).clamp(0, 1).sqrt()
    # Normalize after rotation. Leave a few ULPs at saturation so FP32
    # rounding of diagonal directions cannot push the XYZ norm above one.
    limit = 1. - 3 * torch.finfo(local.dtype).eps
    length = local.norm(dim=1).clamp_min(1e-8)
    xyz = local * (magnitude.clamp_max(limit) / length).unsqueeze(1)
    path.travel_xyz = xyz  # Live diagnostics use the same raw vector as the policy.
    return xyz


def target_features(env):
    stages = getattr(getattr(env, "pursuit", None), "stages", None)
    if stages is None or not hasattr(env.pursuit, "error"):
        return torch.zeros((env.num_envs, 6), device=env.device)
    # Observations are generated after reset and command refresh.
    path = env.pursuit
    c, s = (
        env.scene["robot"].data.heading_w.cos(),
        env.scene["robot"].data.heading_w.sin(),
    )
    x, y = path.error.unbind(1)
    a = torch.atan2(c * y - s * x, c * x + s * y)
    vx, vy = path.velocity.unbind(1)
    target_radial = (vx * x + vy * y) / path.distance.clamp_min(1e-6)
    return torch.stack(
        (
            path.distance,
            a.sin(),
            a.cos(),
            c * vx + s * vy,
            c * vy - s * vx,
            path.approach_speed - target_radial,
        ),
        1,
    )


def reward_group(env, name):
    return env.pursuit.stages.groups[name]
