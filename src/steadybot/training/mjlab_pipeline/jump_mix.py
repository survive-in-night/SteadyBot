"""Mixed Jump MIT exercises. All worlds use the same actor observation layout."""

import math
import torch

from .follow_point import maneuver_route
from .jump_skills import Skills
from .world_rng import uniform_batch

STAND, CROUCH, EXTEND, DRIVE, JUMP, MOVING, MANEUVER, REACH, FOLLOW = range(9)


class MixedSkills(Skills):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.extra = [-1.0] * 3

    def mix(self):
        weights = list(self.weights)
        # 5, 10, 15, 20 percent jumps, including moving jumps at the last stage.
        for _ in range(5 * min(self.level - 1, 3)):
            donor = max(range(4), key=weights.__getitem__)
            weights[donor] -= 1
            weights[JUMP] += 1
        if self.level == 5:
            weights[JUMP] -= 10
            weights[MOVING] += 10
        budget = 10
        for i in sorted(range(5), key=lambda k: self.rates[k] - self.best[k]):
            receiver = STAND if i == 4 else i
            remaining = self.boost[i]
            for donor in sorted(range(4), key=lambda k: -self.rates[k]):
                if donor == receiver or self.rates[donor] <= self.rates[i]:
                    continue
                amount = min(budget, remaining, weights[donor] - 10)
                weights[donor] -= amount
                weights[receiver] += amount
                budget -= amount
                remaining -= amount
                if not remaining or not budget:
                    break
        return weights

    def observe(self, hits, trials):
        # Sparse episode completions do not have to coincide with landing windows.
        for i, n in enumerate(trials[7:]):
            if n:
                self.extra[i] = hits[7 + i] / n
        old = self.level
        super().observe(hits[:7], trials[:7])
        if self.rates[3] < 0.60 or trials[3] < 16:
            self.level = old
            self.streak = 0


GET_UP_GROUP = -2


def jump_groups(ids, count, weights, get_up_fraction, reserve_get_up=False, world_fraction=None):
    """Permute world IDs so the viewer samples all three groups."""
    import math
    stride = max(1, round(count * .618034))
    while math.gcd(stride, count) != 1:
        stride += 1
    rank = (ids * stride + count // 2) % count
    scale = count * (1 - get_up_fraction) / sum(weights)
    stationary = round(weights[JUMP] * scale)
    total = round((weights[JUMP] + weights[MOVING]) * scale)
    groups = torch.where(rank < stationary, JUMP, torch.where(rank < total, MOVING, -1))
    if reserve_get_up:
        end = round(count * (weights[JUMP] + weights[MOVING]) / sum(weights))
        # Override only the recovery quota. Leave the two jump cohorts intact
        # and return unused slots to the ordinary task sampler.
        if world_fraction is not None:
            end = total + int(count * world_fraction)
            if end > count:
                raise ValueError("Get Up and jumps exceed the world count")
        groups = torch.where((rank >= total) & (rank < end), GET_UP_GROUP, groups)
    return groups


def reserve_joint_reach(groups, ditch_count, fraction):
    """Reserve extra ReachPoint worlds once, retaining the random task pool."""
    mix = groups[ditch_count:]
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid ReachPoint fraction")
    quota = round(len(mix) * fraction)
    if not quota:
        return
    # Draw proportionally from the two fixed jump cohorts outside the ditch.
    # Spread the reassigned IDs over the map, including the viewer sample.
    donors = [(mix == task).nonzero().flatten() for task in (JUMP, MOVING)]
    available = sum(map(len, donors))
    if quota >= available:
        raise ValueError("ReachPoint reservation would exhaust the jump cohorts")
    stationary = round(quota * len(donors[0]) / available)
    for ids, count in zip(donors, (stationary, quota - stationary)):
        if count:
            pick = torch.arange(count, device=groups.device) * len(ids) // count
            mix[ids[pick]] = REACH


def sample_task(sample, weights, level, ordinary=False, full_range=False, groups=None, get_up_fraction=0.):
    u, v, a, s = sample.unbind(1)
    # Target episodes keep their task until termination. Only resample ordinary slots.
    if groups is not None:
        # Only the Get Up share remains in the random reset pool. It is
        # converted to a prone/supine start by Jump.reset, never mid-episode.
        weights = list(weights)
        weights[JUMP] = 0 if ordinary else (weights[JUMP] + weights[MOVING]) * get_up_fraction
        weights[MOVING] = 0
    choices = weights[:REACH] if ordinary else weights
    task = torch.zeros_like(u, dtype=torch.long)
    total = sum(choices)
    edge = 0
    for weight in choices[:-1]:
        edge += weight
        task += (u >= edge / total).long()
    if groups is not None:
        task = torch.where(groups >= 0, groups, task)
        task = torch.where(groups == GET_UP_GROUP, STAND, task)
    value = ((v - 1 / 3) * 1.5).clamp(0, 1)
    z = torch.where(task == CROUCH, 0.19 * value, 0.2)
    z = torch.where(task == EXTEND, 0.5 - 0.29 * value, z)
    z = torch.where((task == DRIVE) & (v < 0.35), 0.10 + v, z)
    z = torch.where(
        (task == JUMP) | (task == MOVING),
        0.51 + (0.14 if level <= 3 and not full_range else 0.49) * v,
        z,
    )
    speed = (0.1 + 0.55 * s) * ((task == DRIVE) | (task == MANEUVER) | (task == MOVING))
    return task, torch.stack(
        (speed * (math.tau * a).cos(), speed * (math.tau * a).sin(), z), 1
    )


def height_score(error, w):
    return 0.6 * torch.exp(-(error / w["height_fine_m"]).square()) + 0.4 / (
        1 + (error / w["height_wide_m"]).square()
    )


def turn_feedback(angle_deg, previous, best, yaw_rate, enabled, tilt, dt, cfg):
    """Signed target bearing in degrees. History is absolute radians."""
    bearing = angle_deg.abs().deg2rad()
    change = (previous - bearing) / dt
    toward = yaw_rate * angle_deg.sign()
    # Do not reward translation masquerading as steering. Crossing the rear
    # bearing can legitimately reverse the shortest direction of rotation.
    useful = enabled & (toward > .05) & (change > 0)
    relief = ((angle_deg.abs() - 15.) / 30.).clamp(0, 1) * useful
    gain = ((best - bearing) / dt).clamp(0, 1.3)
    bonus = cfg["turn_per_rad"] * torch.minimum(gain, toward.relu()) * useful * tilt
    away = enabled & (angle_deg.abs() > 5.) & (toward < -.05)
    penalty = cfg["away_per_rad"] * torch.minimum(-change, -toward).clamp(0, 1.3) * away
    return bearing, torch.minimum(best, bearing), 1 - relief, bonus, penalty


def orbit_feedback(previous_xy, xy, error, distance, radius, reach, dt, arc, closing):
    """Measure sustained rotation of the wheel midpoint around a fixed target."""
    delta = (xy - previous_xy) / dt
    tangent = (delta[:, 0] * error[:, 1] - delta[:, 1] * error[:, 0]) / distance.clamp_min(.05)
    radial = ((error + xy - previous_xy).norm(dim=1) - distance) / dt
    active = reach & (distance > radius) & (distance < 1.5)
    # Signed averages cancel balancing oscillations and repeated in/out motion.
    alpha = 1 - math.exp(-dt / .55)
    arc = torch.lerp(arc, tangent.clamp(-2, 2), alpha) * active
    closing = torch.lerp(closing, radial.clamp(-2, 2), alpha) * active
    weight = ((1.5 - distance) / .5).clamp(0, 1)
    severity = ((arc.abs() - .04) / .26).clamp(0, 1)
    return arc, closing, weight * severity * (1 - closing / .10).clamp(0, 1)


def braking_cost(distance, radius, speed, along, yaw, hold_speed, hold_yaw, cfg):
    """Rates for a stationary target. A pivot outside the zone remains free."""
    inside = distance <= radius
    fraction = ((distance - radius) / (.7 - radius).clamp_min(1e-6)).clamp(0, 1)
    limit = hold_speed + max(0., cfg["entry_speed"] - hold_speed) * fraction
    excess = (speed - limit).clamp(0, 1)
    # The XY command is zero inside, so along no longer defines a radial axis.
    lateral = (speed.square() - along.square()).clamp_min(0).sqrt() * ~inside
    orbit = (lateral - .05).clamp(0, 1)
    turning = torch.where(inside, 1., (orbit / .25).clamp_max(1))
    spin = (yaw.abs() - hold_yaw).clamp(0, 2) * turning
    weight = ((.7 - distance) / .1).clamp(0, 1)
    cost = weight * (cfg["overspeed"] * excess + cfg["orbit"] * orbit + cfg["spin"] * spin)
    return limit, lateral, cost


def final_approach_reward(distance, radius, progress, speed, yaw, stopped, dt, cfg, w):
    # Only new distance counts. Reversing over the same patch cannot farm progress.
    outside = (distance > radius) & (distance <= .7)
    advance = (progress / (.2 * dt)).clamp(0, 1)
    control = ((.6 - speed) / .4).clamp(0, 1) * (1 - yaw.abs() / 1.3).clamp(0, 1)
    stall = (stopped - 1.).clamp(0, 1) * (speed < .05) * (yaw.abs() < .25)
    return outside * (cfg["final_approach"] * advance * control - w["stall"] * stall)


def travel_score(cmd, velocity, age, w, approach_weight=1., linear_share=0.):
    speed = cmd.norm(dim=1)
    unit = cmd / speed[:, None].clamp_min(1e-6)
    along = (unit * velocity).sum(1)
    ratio = along / speed.clamp_min(0.1)
    tolerance = (0.2 * speed).clamp_min(0.1)
    error = (velocity - cmd).norm(dim=1)
    # Broad shoulder still distinguishes partial progress from standing still.
    match = 1 / (1 + (error / tolerance).square())
    useful = ratio.clamp(0, 1)
    direction = (along / velocity.norm(dim=1).clamp_min(0.05)).clamp(0, 1) * useful
    ignore = (1 - useful) * ((age - 1.0) / 0.5).clamp(0, 1)
    quality = useful * match
    if linear_share:
        # Project onto the command, retaining a penalty for lateral motion and overshoot.
        linear = (1 - error / speed.clamp_min(.1)).clamp(0, 1).minimum(useful)
        quality = torch.lerp(quality, linear, linear_share)
    reward = w["speed_match"] * quality + w["direction"] * direction
    cost = w["ignore"] * ignore * approach_weight + w["reverse"] * (-ratio).clamp(0, 1)
    return reward, cost, quality, error <= tolerance


def flight_credit(delta, direction, rise, cfg):
    forward = (delta * direction).sum(1).clamp_min(0)
    progress = (forward / cfg["distance_m"]).clamp_max(1)
    obstacle = (rise / cfg["rise_m"]).clamp(0, 1)
    return progress * (cfg["distance"] + cfg["obstacle"] * obstacle)


class Exercises:
    def __init__(self, j):
        zero = torch.zeros_like(j.age)
        self.cfg = j.cfg["mix"]
        self.height_mode = j.cfg.get("universal", {}).get("body_height_reward", "all")
        self.balance_floor = j.cfg.get("universal", {}).get("drive_balance_floor", 0.)
        self.jump_drive = j.cfg.get("universal", {}).get("moving_jump_reward")
        if self.jump_drive:
            self.launch_xy = torch.zeros_like(j.xyz[:, :2])
            self.launch_dir = self.launch_xy.clone()
            self.launch_ground = zero.clone()
            self.uphill_grade = zero.clone()
            self.best_ground = zero.clone()
            self.touch_progress = zero.clone()
        self.terrain = None
        if terrain := j.cfg.get("universal", {}).get("terrain_drive"):
            from .terrain_drive import TerrainDrive
            self.terrain = TerrainDrive(zero, terrain)
        self.motion_credit = torch.ones_like(zero)
        self.tilt_credit = torch.ones_like(zero)
        self.radius = torch.full_like(zero, self.cfg["radius_m"])
        self.mountain_radius = j.cfg.get("universal", {}).get("mountain_reach_radius_m")
        self.route = zero.new_zeros((len(zero), 9))
        self.offset = j.xyz[:, :2].clone()
        self.target = self.offset.clone()
        self.xy = self.offset.clone()
        self.period = zero.clone()
        self.last_segment = j.ticks.clone()
        self.buffers = "distance best hold hold_bonus reset_cost near speed_hold tracked last_error next_change match heading_error last_along inside entered stopped route_phase".split()
        self.orbit_weight = j.cfg.get("universal", {}).get("drive_shaping", {}).get("braking", {}).get("persistent_orbit", 0.)
        self.buffers += ["orbit_arc", "orbit_closing", "orbit_risk", "orbit_cost"]
        self.buffers += ["brake_limit", "lateral_speed", "brake_cost", "best_hold", "hold_gap", "hold_pause", "last_break"]
        for key in self.buffers:
            setattr(self, key, zero.clone())
        self.forced = False
        self.last_success = zero.bool()
        self.finished = zero.bool()
        self.passed = zero.bool()
        self.segment_hit = zero.bool()
        self.switched = zero.bool()
        self.goal_task = zero.bool()
        self.brake = zero.bool()
        self.previous_brake = zero.bool()
        self.goal_velocity = self.offset.clone()
        self.course = j.cfg.get("universal", {}).get("reach_course")
        limits = j.cfg.get("universal", {}).get("reach_hold", {})
        self.hold_speed = limits.get("max_xy_speed_m_s", 0.10)
        self.hold_yaw = limits.get("max_yaw_rate_rad_s", 0.25)
        self.grace_s = limits.get("grace_s", 0.)
        self.turn_cfg = self.course or j.cfg.get("universal", {}).get("reach_turn")
        if self.turn_cfg and "away_per_rad" in self.turn_cfg:
            self.previous_bearing = zero.clone()
            self.approach_weight = torch.ones_like(zero)
            self.turn_bonus = zero.clone()
            self.away_cost = zero.clone()
        else:
            self.turn_cfg = None
        if self.course or self.turn_cfg:
            self.best_bearing = zero.clone()
        if self.course:
            self.spawn_level = torch.zeros_like(j.ticks)
            self.initial_radius = zero.clone()
            self.course_counts = zero.new_zeros(3)

    def quiet_motion(self, speed, yaw_rate):
        return (speed <= self.hold_speed) & (yaw_rate.abs() <= self.hold_yaw)

    def report_course(self, skills):
        if self.course and skills.observe_reach(self.course, *self.course_counts.tolist()):
            self.course_counts.zero_()

    def reset(self, j, env, ids, orientations=None):
        if self.terrain is not None:
            self.terrain.reset(ids)
            if self.jump_drive:
                self.uphill_grade[ids] = 0
                self.best_ground[ids] = -torch.inf
                self.touch_progress[ids] = 0
                self.launch_dir[ids] = 0
        r = uniform_batch(
            env, ids, env.steadybot_episode_counters[ids], 8621, 0.0, 1.0, (12,)
        )
        for key in self.buffers:
            getattr(self, key)[ids] = 0
        if self.forced:
            typ = ids // 32
            j.task[ids] = torch.where(typ < 2, typ + REACH, MANEUVER)
            j.commanded[ids, 0] = torch.where(typ >= 2, 0.5, 0.0)
            j.commanded[ids, 1] = 0.0
            j.commanded[ids, 2] = 0.2
        self.last_segment[ids] = 0
        self.period[ids] = 3 + 5 * r[:, 0]
        self.finished[ids] = self.passed[ids] = self.brake[ids] = self.previous_brake[
            ids
        ] = False
        is_reach = j.task[ids] == REACH
        if self.mountain_radius is not None:
            # Sampled terrain and task can both change on a partial reset.
            mountains = env.land_region[ids] == 2
            self.radius[ids] = torch.where(
                mountains & is_reach, self.mountain_radius, self.cfg["radius_m"]
            )
        radius = torch.where(is_reach, 1.5 + 13.5 * r[:, 1], 0.2 + 0.4 * r[:, 1])
        theta = r[:, 2] * math.tau
        if self.course:
            # Use the new spawn quaternion, not the heading of the previous episode.
            if orientations is None:
                heading = env.scene["robot"].data.heading_w[ids]
            else:
                w, x, y, z = orientations.unbind(1)
                heading = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            level = j.skills.reach_level
            low, high, angle = self.course["levels"][level]
            radius = low + (high - low) * r[:, 1]
            bearing = (2 * r[:, 2] - 1) * math.radians(angle)
            theta = (env.map_yaw[ids] if hasattr(env, "map_yaw") and not getattr(env, "wheel_benchmark", False) else heading) + bearing
            if hasattr(env, "ascent") and not getattr(env, "wheel_benchmark", False):
                uphill = env.ascent[ids] & is_reach
                radius = torch.where(uphill, 2.5, radius)
                theta = torch.where(uphill, heading, theta)
            self.initial_radius[ids] = radius
            self.spawn_level[ids] = level
            # A sampled +270 degrees is physically -90. Use the same shortest
            # angle as the controller so wrapping cannot earn a turn bonus.
            self.best_bearing[ids] = torch.atan2(bearing.sin(), bearing.cos()).abs()
        self.offset[ids] = radius[:, None] * torch.stack((theta.cos(), theta.sin()), 1)
        # Same burst profile as Terrain FollowPoint. The two legs plus burst
        # and initial offset have a conservative path length under 24 m.
        self.route[ids] = torch.stack(
            (
                10 + 4 * r[:, 3],
                10 + 4 * r[:, 4],
                3 + 3 * r[:, 5],
                0.4 + 0.32 * r[:, 6],
                1.6 + 0.32 * r[:, 7],
                0.8 + 0 * r[:, 7],
                math.tau * r[:, 8],
                torch.where(r[:, 9] < 0.5, -1.0, 1.0)
                * (60 + 50 * r[:, 10])
                * math.pi
                / 180,
                1.5 + r[:, 11],
            ),
            1,
        )
        self.distance[ids] = self.best[ids] = radius
        self.goal_task[ids] = j.task[ids] >= REACH
        # The first observation must already point at the target.
        if hasattr(env, "scene"):
            self.xy[ids] = (env.steadybot_episode_start_root_pos if "universal" in j.cfg else env.scene.env_origins)[ids, :2]
            if hasattr(env, "map_yaw") and not getattr(env, "wheel_benchmark", False):
                from .map_spawn import inside_map
                local = self.xy[ids] - env.scene.env_origins[ids, :2]
                offset = self.offset[ids]
                # Reflect offending components, preserving the sampled distance.
                offset = inside_map(local, offset)
                self.offset[ids] = offset
                if self.course:
                    angle = torch.atan2(offset[:, 1], offset[:, 0]) - heading
                    self.best_bearing[ids] = torch.atan2(angle.sin(), angle.cos()).abs()
            self.target[ids] = self.xy[ids] + self.offset[ids]
            if orientations is None:
                yaw = env.scene["robot"].data.heading_w[ids]
            else:
                w, x, y, z = orientations.unbind(1)
                yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            command = self.target_command(self.offset[ids], radius, yaw, is_reach, ids)
            if self.turn_cfg:
                start = torch.atan2(command[:, 1], command[:, 0]).abs()
                self.previous_bearing[ids] = start
                self.best_bearing[ids] = start
                self.approach_weight[ids] = 1.
                self.turn_bonus[ids] = self.away_cost[ids] = 0.
            j.commanded[ids, :2] = torch.where(
                self.goal_task[ids, None], command, j.commanded[ids, :2]
            )

    def target_command(self, error, distance, yaw, reach, ids=None):
        x, y = error.unbind(1)
        c, s = yaw.cos(), yaw.sin()
        direction = torch.stack((x * c + y * s, y * c - x * s), 1)
        radius = self.radius if ids is None else self.radius[ids]
        length = (
            torch.where(reach, (distance - radius) / (2.5 - radius), distance / 2.5)
            .clamp(0, 1)
            .sqrt()
        )
        return (
            direction * (length.clamp_max(0.999999) / distance.clamp_min(1e-6))[:, None]
        )

    def schedule(self, j, slot, sample):
        # A target-only profile has no ordinary slots to sample. Keep the
        # original target through the 20 s boundary until success or reset.
        if j.cfg.get("universal", {}).get("focus") in ("reach_flat", "reach_terrain"):
            return torch.zeros_like(j.task, dtype=torch.bool)
        task, cmd = sample_task(
            sample, j.skills.mix(), j.level, True, full_range="min_push_gain" in j.cfg,
            groups=None if getattr(j, "evaluation", False) else getattr(j, "jump_groups", None),
        )
        change = (slot > j.applied_slot) & (j.phase == 0) & (j.task < REACH)
        if self.forced:
            change.zero_()
        # Explicit returns make the crouch -> neutral transition observable.
        returning = (j.task == CROUCH) & (sample[:, 0] < 0.5)
        if j.cfg.get("posture_assist"):
            returning |= (j.task == EXTEND) & (sample[:, 0] < 0.5)
        task = torch.where(returning, STAND, task)
        cmd[:, :2].masked_fill_(returning[:, None], 0)
        cmd[:, 2].masked_fill_(returning, 0.2)
        j.crouched = torch.where(change, j.reached, j.crouched)
        j.returning = torch.where(change, returning.float(), j.returning)
        j.task = torch.where(change, task, j.task)
        j.commanded = torch.where(change[:, None], cmd, j.commanded)
        if hasattr(j, "depth_paid"):
            j.depth_paid &= ~change
        j.applied_slot = torch.where(change, slot, j.applied_slot)
        self.last_segment.masked_fill_(change, 0)
        return change

    def commands(self, j, env, d, changed):
        segment = (j.slot_age / self.period.clamp_min(3)).long()
        if self.forced:
            segment = torch.where(
                j.slot_age >= 3,
                torch.where(
                    torch.arange(len(segment), device=segment.device) < 96, 1, 2
                ),
                0,
            )
        maneuver = j.task == MANEUVER
        self.switched = maneuver & (segment != self.last_segment)
        self.last_segment = segment
        self.brake = maneuver & (segment % 3 == 1)
        turn = maneuver & (segment % 3 == 2)
        x, y = j.xyz[:, :2].clone().unbind(1)
        j.xyz[:, 0] = torch.where(turn, -y, x)
        j.xyz[:, 1] = torch.where(turn, x, y)
        j.xyz[:, :2].masked_fill_(self.brake[:, None], 0.0)
        # Keep the reference frame fixed through a turn.
        self.segment_hit = torch.where(
            self.previous_brake, j.held >= 1.0 - 1e-5, self.tracked.bool()
        )
        j.held.masked_fill_(self.switched, 0)
        j.trial_hit.masked_fill_(self.switched, 0)
        self.previous_brake = self.brake.clone()
        self.speed_hold.masked_fill_(changed | self.switched, 0.0)
        self.tracked.masked_fill_(changed | self.switched, 0.0)
        self.last_along = torch.where(
            changed | self.switched, 0.0, self.last_along + env.step_dt
        )
        self.goal_task = j.task >= REACH
        reach = j.task == REACH
        follow = j.task == FOLLOW
        delta, velocity, self.route_phase = maneuver_route(j.age, self.route, 0.2)
        self.goal_velocity = velocity * follow[:, None]
        self.target = (
            (env.steadybot_episode_start_root_pos if "universal" in j.cfg else env.scene.env_origins)[:, :2] + self.offset + delta * follow[:, None]
        )
        if hasattr(env, "map_yaw") and not getattr(env, "wheel_benchmark", False) and not self.course:
            from .map_spawn import EDGE
            local = self.target - env.scene.env_origins[:, :2]
            bounce = (local.abs() > EDGE) & follow[:, None]
            self.target -= 2 * local.sign() * (local.abs() - EDGE).relu() * bounce
            self.goal_velocity = torch.where(bounce, -self.goal_velocity, self.goal_velocity)
        previous_xy = self.xy
        self.xy = env.sim.data.geom_xpos[:, j.wheels, :2].mean(1)
        error = self.target - self.xy
        self.distance = error.norm(dim=1)
        if self.orbit_weight:
            self.orbit_arc, self.orbit_closing, self.orbit_risk = orbit_feedback(
                previous_xy, self.xy, error, self.distance, self.radius, reach,
                env.step_dt, self.orbit_arc, self.orbit_closing)
        command = self.target_command(error, self.distance, d.heading_w, reach)
        j.xyz[:, :2] = torch.where(self.goal_task[:, None], command, j.xyz[:, :2])
        remaining = (j.interval - (j.ticks % j.interval)) * env.step_dt
        self.next_change = torch.where(
            maneuver,
            torch.minimum(
                remaining, self.period - j.slot_age % self.period.clamp_min(3)
            ),
            remaining,
        )
        self.end = torch.where(reach, 45.0, self.route[:, :3].sum(1) + 8)
        self.next_change = torch.where(
            self.goal_task, (self.end - j.age).clamp_min(0), self.next_change
        )

    def targets(self, j, dt, fall, settled, along):
        reach = j.task == REACH
        follow = j.task == FOLLOW
        inside = self.distance <= self.radius
        entry = inside & ~self.entered.bool()
        exit_zone = ~inside & self.inside.bool()
        self.entered = torch.maximum(self.entered, inside.float())
        self.inside = inside.float()
        previous_hold = self.hold
        holding = inside & j.quiet & settled & ~fall
        self.hold_pause = torch.zeros_like(previous_hold)
        if self.grace_s:
            # One cumulative budget per streak. Restabilizing after a brief
            # contact loss freezes progress but is not another bad sample.
            active = reach & inside & ~fall & (previous_hold > 0)
            unstable = ~j.support.all(1) | (j.vz.abs() >= .18) | (j.tilt_cosine <= .94)
            gap = self.hold_gap + dt * (~j.quiet | unstable)
            keep = active & (gap <= self.grace_s + 1e-6)
            self.hold_gap = torch.where(keep, gap, 0.)
            self.hold_pause = (keep & ~holding).float()
            # Retain the last interruption across viewer frames.
            reason = ((self.distance > self.radius).float() + 2 * (j.xy_speed > self.hold_speed)
                      + 4 * (j.yaw_rate.abs() > self.hold_yaw) + 8 * ~j.support.all(1)
                      + 16 * (j.tilt_cosine <= .94) + 32 * (j.vz.abs() >= .18))
            self.last_break = torch.where(reach & (previous_hold > 0) & ~holding & (reason > 0),
                                          reason, self.last_break)
        self.hold = torch.where(holding, previous_hold + dt, previous_hold * self.hold_pause)
        self.near += inside.float() * dt
        progress = (self.best - self.distance).clamp(0, dt * 1.5)
        self.best = torch.minimum(self.best, self.distance)
        self.stopped = torch.where((along < 0.05) & ~inside, self.stopped + dt, 0.0)
        w = j.w
        reach_reward = (
            w["entry"] * entry * self.tilt_credit - w["exit"] * exit_zone + w["approach"] * progress * self.motion_credit
        ) / dt
        reach_reward += w["zone"] * inside * self.tilt_credit
        if self.terrain is None:
            reach_reward -= w["stall"] * (self.stopped > 1)
        # Gate only positive approach credit. Retreat and exit costs stay intact.
        approach = along.clamp(-1, 1)
        approach = torch.where(approach > 0, approach * self.motion_credit, approach)
        follow_reward = w["follow_near"] * self.tilt_credit * torch.exp(
            -(self.distance / 0.5).square()
        ) + w["approach"] * approach * (~inside)
        if u:=j.cfg.get("universal"):
            near=self.distance<=.7
            brake = (self.hold_speed - j.xy_speed).clamp(-1, .1)
            # Keep the zone credit independent of the continuous hold timer.
            # Score margins only after all checks pass, including stable contact.
            rate = u["hold"]
            if u.get("hold_quality", 0):
                margins = (
                    (1 - self.distance / self.radius).clamp(0, 1)
                    + (1 - j.xy_speed / self.hold_speed).clamp(0, 1)
                    + (1 - j.yaw_rate.abs() / self.hold_yaw).clamp(0, 1)
                    + (1 - j.vz.abs() / 0.18).clamp(0, 1)
                    + ((j.tilt_cosine - 0.94) / 0.06).clamp(0, 1)
                )
                rate = rate + u["hold_quality"] * (margins / 5)
            if shaping := u.get("drive_shaping"):
                if braking := shaping.get("braking"):
                    self.brake_limit, self.lateral_speed, cost = braking_cost(
                        self.distance, self.radius, j.xy_speed, along, j.yaw_rate,
                        self.hold_speed, self.hold_yaw, braking)
                    self.brake_cost = cost * reach * ~fall
                    self.orbit_cost = self.orbit_weight * self.orbit_risk * reach * ~fall
                    reach_reward -= self.brake_cost + self.orbit_cost
                fresh = self.hold > self.best_hold
                rate = rate + shaping["hold_progress"] * fresh * (self.hold / 2.).clamp_max(1)
                self.best_hold = torch.maximum(self.best_hold, self.hold)
                finish = final_approach_reward(self.distance, self.radius, progress, j.xy_speed,
                                               j.yaw_rate, self.stopped, dt, shaping, w)
                reach_reward += torch.where(finish > 0, finish * self.motion_credit, finish)
            self.hold_bonus = rate * (reach & holding) * self.tilt_credit
            # Charge a lost streak once, in points rather than points/second.
            # Falls already have their own terminal cost. Episode reset clears hold.
            interrupted = reach & (previous_hold > 0) & (self.hold == 0) & ~fall
            self.reset_cost = interrupted * (
                u.get("hold_reset", 0) + u.get("hold_reset_per_s", 0) * previous_hold
            )
            if u.get("drive_shaping"):
                brake = torch.where((brake > 0) & ~inside, brake * (progress > 0), brake)
            brake = torch.where(brake > 0, brake * self.tilt_credit, brake)
            reach_reward += self.hold_bonus - self.reset_cost / dt + u["brake"] * near * brake
            reach_reward+=u["return_gain"]*self.entered*~inside*approach
            reach_reward-=u["circle"]*~inside*(j.xy_speed-along.abs()).relu()
            follow_reward-=w["approach"]*approach.relu()*~inside*near
        self.finished = self.goal_task & (
            fall | (j.age >= self.end) | (reach & (self.hold >= 2 - 1e-5))
        )
        self.passed = ~fall & (
            (reach & (self.hold >= 2 - 1e-5))
            | (follow & inside & (self.near >= 0.7 * j.age))
        )
        self.last_success = self.finished & self.passed
        if self.turn_cfg:
            reach_reward += self.turn_bonus - self.away_cost
        elif self.course:
            # Pay only new best alignment outside braking range. Oscillating
            # around the same heading cannot repeatedly collect this bonus.
            bearing = torch.deg2rad(self.heading_error.abs())
            gain = (self.best_bearing - bearing).clamp(0, 1.3 * dt)
            self.best_bearing = torch.minimum(self.best_bearing, bearing)
            reach_reward += self.course["turn_per_rad"] * gain * self.tilt_credit / dt * (self.distance > 0.7)
        if self.course:
            # Old episodes keep their target when the level advances.
            done = self.finished & (self.spawn_level == j.skills.reach_level)
            advanced = self.initial_radius - self.best >= 0.3 * (self.initial_radius - self.radius)
            self.course_counts += torch.stack((done, done & self.passed, done & advanced & ~fall)).sum(1)
        return torch.where(reach, reach_reward, follow_reward * follow).masked_fill(
            fall, 0.0
        )

    def reward(
        self,
        j,
        env,
        err,
        credit,
        both,
        posture,
        stationary,
        fall,
        settled,
        velocity,
        blend,
    ):
        dt = env.step_dt
        w = j.w
        cmd = j.xyz[:, :2]
        speed = cmd.norm(dim=1)
        moving = posture & ~stationary
        self.heading_error = torch.rad2deg(torch.atan2(cmd[:, 1], cmd[:, 0]))
        approach_weight = 1.
        if self.turn_cfg:
            enabled = (j.task == REACH) & (self.distance > .7) & moving & ~fall
            (self.previous_bearing, self.best_bearing, self.approach_weight,
             self.turn_bonus, self.away_cost) = turn_feedback(
                self.heading_error, self.previous_bearing, self.best_bearing,
                j.yaw_rate, enabled, self.tilt_credit, dt, self.turn_cfg,
            )
            approach_weight = self.approach_weight
        shaping = j.cfg.get("universal", {}).get("drive_shaping")
        if not shaping:
            reward, cost, quality, accurate = travel_score(
                cmd, velocity, self.last_along, w, approach_weight
            )
        if self.terrain is not None:
            from .terrain_drive import terrain_factors
            from .universal import ground
            cfg = self.terrain.cfg
            wheels = env.sim.data.geom_xpos[:, j.wheels]
            center = wheels[:, :, :2].mean(1)
            samples = ground(env, center[:, None] + j.slope_offsets)
            self.slope_samples = samples
            surface = ground(env, center)
            yaw = env.scene["robot"].data.heading_w
            forward = torch.stack((yaw.cos(), yaw.sin()), 1)
            world = forward * cmd[:, :1] + torch.stack((-forward[:, 1], forward[:, 0]), 1) * cmd[:, 1:]
            direction = world / speed[:, None].clamp_min(1e-6)
            grade, height_weight = terrain_factors(samples, surface, direction, j.slope_offsets[0, 0], cfg)
            driving = (j.task == DRIVE) | (j.task == MANEUVER) | self.goal_task
            if shaping:
                # Accept the whole attainable uphill band. Matching the original
                # command must never pay less than slowing down on a climb.
                along_ratio = (cmd * velocity).sum(1) / speed.square().clamp_min(1e-8)
                minimum = 1 - shaping["uphill_relief"] * grade
                reference = cmd * torch.maximum(minimum, along_ratio.clamp_max(1))[:, None]
                reward, cost, quality, accurate = travel_score(
                    reference, velocity, self.last_along, w, approach_weight, shaping["linear_share"]
                )
            near = self.goal_task & (self.distance <= .7)
            ring = near & (j.task == REACH) & (self.distance > self.radius)
            active = driving & moving & (~near | ring) & ~fall & ~self.brake
            if self.jump_drive:
                # Keep terrain timers alive across grounded preparation.
                ground_jump = (j.task == MOVING) & ~fall & j.support.any(1)
                active = active | ground_jump
                self.uphill_grade.copy_(grade * ground_jump)
            omega = env.action_manager.get_term("torque").mit_diag[:, 2::4, 1]
            climb, traction_cost = self.terrain.step(
                dt, wheels, surface, direction, forward, omega, j.support, active,
                (cmd[:, 0] > .5 * speed) & (j.yaw_rate.abs() < .6), self.last_along == 0,
                grade=grade, approach_weight=approach_weight,
            )
            extra = (cfg["uphill_speed"] - w["speed_match"]) * grade
            mastery = j.skills.reach_mastery if self.course else max(0., j.skills.rates[3])
            speed_bonus = (mastery * w["speed_match"] + (1 + mastery) * extra) * quality
            # Preserve new uphill progress through braking, never the speed bonus.
            if "gravity_match" in cfg:
                from .terrain_drive import gravity_credit
                motor = env.action_manager.get_term("torque")
                slope = ((samples[:, :2] - samples[:, 2:]) * forward).sum(1) / (2 * j.slope_offsets[0, 0])
                climb = climb + cfg["gravity_match"] * gravity_credit(
                    motor._delivered_torque[:, 2::4], slope, climb, j.support,
                    float(env.sim.mj_model.body_subtreemass[j.base]), cfg["climb"])
            reward = torch.where(near, 0., reward + speed_bonus * active) + climb + self.terrain.support_gain
            # A stationary wheel already incurs the tracking "ignore" cost.
            # Use the stronger signal, preserving the legacy reverse cost.
            cost = torch.maximum(cost + self.terrain.rollback_cost, traction_cost)
            if shaping:
                # The final approach has its own stall and braking terms.
                cost = torch.where(near & (j.task == REACH), self.terrain.rollback_cost, cost)
        elif "universal" in j.cfg:
            mastery = j.skills.reach_mastery if self.course else max(0., j.skills.rates[3])
            reward=torch.where(self.goal_task & (self.distance<=.7),0.,reward+mastery*w["speed_match"]*quality)
        self.speed_hold = torch.where(
            accurate & moving & settled, self.speed_hold + dt, 0.0
        )
        self.tracked.masked_fill_(self.speed_hold >= 1 - 1e-5, 1.0)
        h = height_score(err, w)
        self.match = torch.where(moving, quality, h)
        # Keep the physical measurement for diagnostics. A disabled height
        # objective must not discount support, attitude or stopping either.
        if self.height_mode != "all":
            self.ignore_height = (j.task >= DRIVE) if self.height_mode == "posture" else torch.ones_like(stationary)
            h = h.masked_fill(self.ignore_height, 1.)
        # A change in the reference must not generate a progress impulse.
        valid = (blend >= 1) & (j.slot_age >= 0.6 + dt) & stationary
        improvement = (self.last_error - err.abs()) * valid
        self.last_error = err.abs()
        pose_quality = h
        if self.terrain is not None:
            height_weight = torch.where(driving, height_weight, 1.)
            pose_quality = 1 - height_weight * (1 - h)
        standing = credit * stationary * pose_quality * self.tilt_credit
        if j.cfg.get("universal", {}).get("focus") == "jump_mix":
            # Stand alone: give up passive pose credit while drifting or spinning.
            quiet = torch.exp(-.5 * ((j.xy_speed / .10).square() + (j.yaw_rate / .25).square()))
            standing = torch.where((j.task == STAND) & ~j.rising, standing * (.5 + .5 * quiet), standing)
        drive = credit * moving * self.motion_credit
        # A fresh policy needs a balance signal before it can match speed.
        balance = quality * drive
        if self.balance_floor:
            floor = self.balance_floor
            if shaping:
                floor *= 1 - shaping["balance_decay"] * min(1., mastery)
                # No passive income for parking in the braking ring.
                ring = near & (j.task == REACH) & (self.distance > self.radius)
                closing = (cmd * velocity).sum(1) / speed.clamp_min(1e-6)
                floor = floor * torch.where(ring, (closing / .1).clamp(0, 1), 1.)
            balance = ((1 - self.balance_floor) * balance
                       + floor * drive * both * self.tilt_credit).masked_fill(fall, 0.)
        if self.orbit_weight:
            # Remove passive driving credit only during an unproductive orbit.
            balance = balance * (1 - self.orbit_risk)
        j.terms["height"] = (
            w["height"] * credit * stationary * h * self.tilt_credit * both
            + w["drive_height"] * h * balance * both
        )
        j.terms["level"] = (
            w["level"] * standing
            + w["drive_balance"] * balance
            - j.roll_cost
            - j.pitch_cost
        )
        j.terms["support"] = w["support"] * standing * both
        j.terms["travel"] = (
            w["travel"] * standing * torch.exp(-velocity.square().sum(1) / 0.01)
            + drive * reward
            - cost * moving
        )
        if self.jump_drive and self.terrain is not None:
            cfg = self.jump_drive
            running = ground_jump & (j.phase == 0) & ~j.stable_landing
            rollback = self.terrain.rollback_cost
            # During preload and recovery allow short balance corrections.
            # The terrain timer charges only sustained uphill retreat.
            penalty = torch.where(running, cost, torch.maximum(traction_cost, rollback))
            penalty = penalty + cfg["rollback_extra"] * rollback
            # Repeated jumps can go straight from recovery into preload.
            # Pay progress while supported even if there is no driving interval.
            rate = cfg["travel_scale"] * reward - penalty
            j.terms["travel"] += rate * ground_jump

            # Measure retained displacement at stable landing, in the launch frame.
            xy = env.sim.data.subtree_com[:, j.base, :2]
            takeoff = (j.task == MOVING) & j.departing
            self.launch_xy = torch.where(takeoff[:, None], xy, self.launch_xy)
            self.launch_dir = torch.where(takeoff[:, None], direction, self.launch_dir)
            self.launch_ground = torch.where(takeoff, surface, self.launch_ground)
            delta = xy - self.launch_xy
            along = (delta * self.launch_dir).sum(1)
            self.touch_progress = torch.where(j.touchdown, along, self.touch_progress)
            landed = j.stable_landing & (j.task == MOVING) & ~fall
            credit_m = flight_credit(delta, self.launch_dir, surface - self.launch_ground, cfg)
            # Update the record only on support, never from terrain under a flying robot.
            record = torch.where(torch.isfinite(self.best_ground), self.best_ground, surface)
            fresh = (surface - record).clamp_min(0)
            self.best_ground = torch.where(
                ground_jump & ((j.phase == 0) | landed), torch.maximum(record, surface), record
            )
            credit_m += cfg["new_height_per_m"] * fresh * (along > 0)
            j.terms["travel"] += credit_m * landed / dt
            # Keep the summit payment and any shortfall penalties intact.
            retreat = (self.touch_progress.clamp_min(0) - along).clamp_min(0)
            discount = (retreat / cfg["rollback_m"]).clamp_max(1)
            j.terms["apex"] -= j.terms["apex"].relu() * discount * landed
            self.launch_dir.masked_fill_((landed | fall)[:, None], 0.)
        j.terms["travel"] -= (
            (velocity - cmd).square().sum(1).clamp_max(1) * (~posture) * (speed > 0)
        )
        j.terms["height_error"] = -w["height_error"] * (1 - h) * stationary
        if self.balance_floor:
            j.terms["height_error"] -= w["height_error"] * (1 - h) * moving * both * ~fall
        j.terms["height_progress"] = w["height_progress"] * improvement / dt
        if self.terrain is not None:
            for key in ("height", "height_error", "height_progress"):
                j.terms[key] = j.terms[key] * height_weight
        if not j.manual:
            along = (velocity * cmd).sum(1) / speed.clamp_min(1e-6)
            j.terms["target"] = self.targets(j, dt, fall, settled, along)
            j.success = torch.where(self.goal_task, self.passed, j.success)
            env.steadybot_course_complete.copy_(self.passed & self.finished)
        else:
            j.terms["target"] = torch.zeros_like(err)
