"""Ditch and two-step courses with a shared jump cue and paired solo gates."""
import math
import torch
from .world_rng import uniform_batch
from .ditch_rewards import GapRewards

DECK = .4
SOLO_TRIALS = 128
SOLO_SEED = 742


def stair_dimensions(cfg):
    tread = cfg["tread_m"]
    low, high = cfg["rise_m"]
    if not (0 < cfg["fraction"] <= 1 and 0 < tread < 6 and 0 < low <= high < DECK):
        raise ValueError("Invalid stair fraction, tread length or step height")
    return tread, low, high


def scheduled_rise(stairs, update):
    """Maximum rise for new episodes, independent of ditch promotions."""
    plan = stairs["curriculum"]
    _, low, high = stair_dimensions(stairs)
    if not (low <= plan["start_m"] <= high and plan["interval"] > 0
            and plan["increment_m"] > 0 and 0 <= plan["replay_fraction"] < 1):
        raise ValueError("Invalid stair curriculum")
    increments = max(0, update - plan["start_update"]) // plan["interval"]
    return round(min(high, plan["start_m"] + increments * plan["increment_m"]), 6)


def add_banks(spec, stairs=None):
    import mujoco
    floors = [("near", -3., 3., DECK / 2), ("far", 3.05, 3., DECK / 2)]
    if stairs:
        tread, low, _ = stair_dimensions(stairs)
        floors.append(("step", tread / 2, tread / 2, DECK / 2 + low if stairs["fraction"] == 1 else -32.))
        if stairs["fraction"] == 1:
            floors[1] = ("far", 3. + tread, 3., DECK / 2 + 2 * low)
    for side, x, half_length, z in floors:
        spec.body("task_objects").add_geom(
            name=f"dsl_{side}_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_length, 2., DECK / 2], pos=[x, 0., z], priority=2,
            solref=[.008, 1], solimp=[.92, .98, .002, .5, 2],
            friction=[1., .004, .0001])
    return spec


class Ditch:
    def __init__(self, env, cfg):
        self.cfg = cfg
        if codec := cfg.get("range_command"):
            if not (math.isfinite(codec["span_m"]) and codec["span_m"] > 0 and 0 < codec["edge_norm"] < 1):
                raise ValueError("Invalid obstacle range command")
        self.level = self.streak = 0
        self.count = round(env.num_envs * cfg.get("fraction", 1.))
        self.active = torch.arange(env.num_envs, device=env.device) < self.count
        self.near_id = env.sim.mj_model.geom("task_objects/dsl_near_floor").id
        self.width = torch.zeros(env.num_envs, device=env.device)
        self.target = self.width.new_tensor(cfg["widths_m"][0])
        self.distance = self.width.new_tensor(cfg["approach_m"][0])
        self.result = torch.full_like(self.width, -1.)
        self.probes = min(SOLO_TRIALS, self.count)
        self.solo_interval = cfg.get("solo_interval", 0)
        self.last_solo = None
        self.training_rate = -1.
        if "solo_interval" in cfg and (
            type(self.solo_interval) is not int or self.solo_interval < 1
            or cfg["windows"] < 1 or not 0 < cfg["threshold"] <= 1
        ):
            raise ValueError("Invalid independent ditch progression settings")
        self.gap_count = self.count
        self.stairs = torch.zeros_like(self.active)
        self.step_id = None
        self.step_height = self.width.clone()
        self.second_step = self.width.bool()
        self.stair_plan = cfg.get("stairs", {}).get("curriculum")
        if self.stair_plan:
            self.rise_limit = self.width.new_tensor(scheduled_rise(cfg["stairs"], 0))
        self.stairs_only = False
        if stairs := cfg.get("stairs"):
            self.tread, self.low_step, self.high_step = stair_dimensions(stairs)
            if "speed" in stairs and not ("speed_by_level" in cfg and math.isfinite(stairs["speed"])
                                          and stairs["speed"] > 0 and 0 < stairs.get("actor_xy", 0) <= 1):
                raise ValueError("Mixed stairs require a positive speed and a normalized XY command")
            if "stop" not in cfg:
                raise ValueError("A staircase requires a controlled stop on top")
            self.step_id = env.sim.mj_model.geom("task_objects/dsl_step_floor").id
            self.stairs_only = stairs["fraction"] == 1
            first = 0 if self.stairs_only else max(
                self.probes, self.count - round(self.count * stairs["fraction"]))
            self.stairs[first:self.count] = True
            if not self.stairs_only:
                self.gap_count = first
        self.widths = self.width.new_tensor(cfg["widths_m"])
        self.approaches = self.width.new_tensor(cfg["approach_m"])
        if self.stairs_only and not all(self.low_step <= v <= self.high_step for v in cfg["widths_m"]):
            raise ValueError("Standalone stair levels must be within rise_m")
        self.speeds = None
        if "speed_by_level" in cfg:
            speeds = cfg["speed_by_level"]
            if (len(speeds) != len(self.widths) or sorted(speeds) != speeds
                    or not all(math.isfinite(v) and v > 0 for v in speeds)):
                raise ValueError("Expected one positive, nondecreasing speed per ditch level")
            self.speeds = self.width.new_tensor(speeds)
            commands = cfg["actor_xy_by_level"]
            if (len(commands) != len(speeds) or sorted(commands) != commands
                    or any(a == b and x != y for a, b, x, y in zip(commands, commands[1:], speeds, speeds[1:]))
                    or not all(0 < v <= 1 for v in commands)):
                raise ValueError("Ditch actor commands must increase with speed within (0, 1]")
            self.command_scales = self.speeds / self.width.new_tensor(commands)
        if limit := cfg.get("overspeed"):
            if not (limit["margin_m_s"] >= 0 and limit["ramp_m_s"] > 0 and limit["cost_per_s"] >= 0):
                raise ValueError("Invalid ditch overspeed limits")
        flight = cfg.get("flight", {})
        if "ideal_departure_m" in flight:
            near, far = flight["ideal_departure_m"]
            if not (0 <= near < far < flight["edge_window_m"] and 0 < flight["full_credit_speed_ratio"] <= 1):
                raise ValueError("Invalid ditch departure window or speed ratio")
        self.landing_fraction = flight.get("timing_landing_fraction", 0.)
        if not 0 <= self.landing_fraction <= 1 or (
            self.landing_fraction and ("stop" not in cfg or "timely_bonus" not in flight)
        ):
            raise ValueError("Deferred timing credit requires a timing bonus and landing checks")
        self.command_scale = torch.ones_like(self.width)
        if "actor_xy" in cfg:
            if not (0 < cfg["actor_xy"] <= 1 and cfg["speed"] > 0):
                raise ValueError("Invalid fixed course speed command")
            self.command_scale.fill_(cfg["speed"] / cfg["actor_xy"])
        self.speed = torch.full_like(self.width, cfg.get("speed", 0.))
        self.yaw_limits = self.width.new_tensor(cfg.get(
            "yaw_by_level_deg", [cfg.get("yaw_range_deg", 0.)] * len(self.widths)))
        if self.yaw_limits.shape != self.widths.shape:
            raise ValueError("Each ditch level needs a heading range")
        if self.widths.shape != self.approaches.shape:
            raise ValueError("Each ditch width needs a matching approach distance")
        # Fractions describe all ditch starts. The first 128 stay at the
        # current width for PPO diagnostics. Neither band includes stairs.
        replay, preview = cfg.get("replay_fraction", 0.), cfg.get("preview_fraction", 0.)
        if min(replay, preview) < 0 or replay + preview > 1:
            raise ValueError("Ditch replay and preview fractions must fit in one sample")
        eligible = self.gap_count - self.probes
        scale = self.gap_count / eligible if eligible else 0.
        if (replay + preview) * scale > 1:
            scale = 1. / (replay + preview)
        self.replay_probability = replay * scale
        self.preview_probability = preview * scale
        self.current_level = torch.zeros((), dtype=torch.long, device=env.device)
        self.prev_speed = self.width.clone()
        self.acceleration = self.width.clone()
        self.dt = getattr(env, "step_dt", .02)
        self.far_id = env.sim.mj_model.geom("task_objects/dsl_far_floor").id
        self.triggered = self.width.bool()
        self.launched = self.width.bool()
        self.confirmed = self.width.bool()
        self.crossed = self.width.bool()
        self.best = self.width.clone()
        self.edge_until = self.width.clone()
        self.settled = self.width.bool()
        self.hold = self.width.clone()
        self.heading = self.width.clone()
        self.bearing = self.width.clone()
        self.last_speed = self.width.clone()
        self.rate = -1.
        self.cue = self.width.clone()
        self.lift_com = self.width.clone()
        self.rise = self.width.clone()
        self.clearance = self.width.clone()
        self.launch_speed = self.width.clone()
        self.launch_vz = self.width.clone()
        self.launch_distance = self.width.clone()
        self.edge_distance = self.width.clone()
        self.pending_timing = self.width.clone()
        self.paid = self.width.bool()
        self.takeoff_stats = self.width.new_zeros(3)
        self.help_scale = self.width.new_zeros(())
        self.help_used = self.width.clone()
        self.gap_rewards = GapRewards(self) if "gap_rewards" in cfg else None
        self.assist = cfg.get("assist")
        if self.assist:
            a = self.assist
            if not (a["off"] > a["fade_from"] >= 0 and 0 <= a.get("wheel", 0.) <= 1
                    and all(abs(a[k]) <= 1 for k in ("hip", "knee"))):
                raise ValueError("Invalid ditch assistance schedule or normalized residual")
            if "wheel" in a and not (0 < a["speed_error_m_s"] < math.inf):
                raise ValueError("Ditch assist needs a positive speed error scale")
            ids = torch.arange(env.num_envs, device=env.device)
            self.guided = self.active & ~self.stairs & (ids >= self.probes) & (ids % 4 != 3)
            self.bias = self.width.new_tensor([self.assist["hip"], self.assist["knee"]] * 2)
            if "wheel" in a:
                self.wheel_delta = self.width.clone()
                self.approach_vx = self.width.clone()
                self.both_loaded = self.width.bool()

    def levels(self, ids, draw):
        # A device scalar keeps the reset graph valid across promotions.
        eligible = (ids >= self.probes) & (ids < self.gap_count)
        previous = (draw * self.current_level / max(self.replay_probability, 1e-8)).long()
        replay = eligible & (draw < self.replay_probability)
        levels = torch.where(replay, previous.minimum((self.current_level - 1).clamp_min(0)), self.current_level)
        if self.preview_probability:
            preview = eligible & (draw >= 1. - self.preview_probability)
            levels = torch.where(preview, (self.current_level + 1).clamp_max(len(self.widths) - 1), levels)
        if self.stair_plan and not self.stairs_only:
            # Match the independent stair approach regardless of the gap level.
            levels = levels.masked_fill(self.stairs[ids], 0)
        return levels

    def spawn(self, env, ids, positions, orientations):
        rand = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9762, 0., 1.)
        active = self.active[ids]
        draw = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9763, 0., 1.)
        levels = self.levels(ids, draw)
        distance = self.approaches[levels] + .2 * (rand - .5)
        for bank in (self.near_id, self.far_id):
            env.sim.model.geom_pos[ids, bank, 2] = torch.where(active, DECK / 2, -32.)
        old = positions.clone()
        rotation = orientations.clone()
        self.width[ids] = self.widths[levels]
        if self.step_id is not None:
            steps = self.stairs[ids]
            if self.stairs_only:
                height = self.width[ids]
            elif self.stair_plan:
                # Sample once per episode. The device scalar can change without
                # recapturing reset graphs or moving a tread under a robot.
                u = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9765, 0., 1.)
                replay = self.stair_plan["replay_fraction"]
                step = self.stair_plan["increment_m"]
                lower = ((self.rise_limit - self.low_step) / step).round()
                previous_height = self.low_step + step * (u * lower / max(replay, 1e-8)).floor()
                height = torch.where(u < replay, previous_height.minimum(self.rise_limit), self.rise_limit)
            else:
                # Shorter risers on early and replay levels, sampled independently
                # of the distance and heading. The gate worlds stay over a gap.
                u = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9765, 0., 1.)
                difficulty = levels / max(1, len(self.widths) - 1)
                height = self.low_step + (self.high_step - self.low_step) * u * (.5 + .5 * difficulty)
            self.step_height[ids] = torch.where(steps, height, 0.)
            self.width[ids] = torch.where(steps, self.tread, self.width[ids])
            geom_pos = env.sim.model.geom_pos
            geom_pos[ids, self.step_id, 2] = torch.where(steps, DECK / 2 + height, -32.)
            geom_pos[ids, self.far_id, 2] = torch.where(active, DECK / 2 + 2 * self.step_height[ids], -32.)
        self.speed[ids] = self.speeds[levels] if self.speeds is not None else self.cfg["speed"]
        if self.speeds is not None:
            self.command_scale[ids] = self.command_scales[levels]
        stairs = self.cfg.get("stairs")
        if stairs and "speed" in stairs:
            self.speed[ids] = torch.where(steps, stairs["speed"], self.speed[ids])
            self.command_scale[ids] = torch.where(steps, stairs["speed"] / stairs["actor_xy"], self.command_scale[ids])
        self.help_used[ids] = 0.
        if hasattr(self, "wheel_delta"):
            self.wheel_delta[ids] = self.approach_vx[ids] = 0.
            self.both_loaded[ids] = False
        if self.gap_rewards is not None:
            self.gap_rewards.reset(ids)
        self.paid[ids] = False
        self.second_step[ids] = False
        self.pending_timing[ids] = 0.
        self.launch_distance[ids] = 0.
        self.edge_distance[ids] = distance
        env.sim.model.geom_pos[ids, self.far_id, 0] = 3. + self.width[ids]
        positions[:, :2] = env.scene.env_origins[ids, :2]
        positions[:, 0] -= distance
        positions[:, 2] += DECK
        orientations.zero_()
        yaw = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9764, -1., 1.)
        if "yaw_by_level_deg" in self.cfg:
            yaw *= self.yaw_limits[levels] * (math.pi / 180)
        else:
            yaw *= math.radians(self.cfg.get("yaw_range_deg", 0.))
        orientations[:, 0] = (yaw / 2).cos()
        orientations[:, 3] = (yaw / 2).sin()
        self.heading[ids] = yaw
        self.bearing[ids] = yaw.abs()
        self.edge_until[ids] = self.hold[ids] = self.last_speed[ids] = 0.
        self.settled[ids] = False
        positions.copy_(torch.where(active[:, None], positions, old))
        orientations.copy_(torch.where(active[:, None], orientations, rotation))
        env.push_schedule[ids, 0] = torch.where(active, -1., env.push_schedule[ids, 0])
        self.triggered[ids] = self.launched[ids] = self.confirmed[ids] = self.crossed[ids] = False
        self.prev_speed[ids] = self.acceleration[ids] = 0.
        self.best[ids] = -distance
        for field in (self.rise, self.clearance, self.launch_speed, self.launch_vz, self.lift_com):
            field[ids] = 0.

    def schedule(self, update):
        if self.stair_plan:
            self.rise_limit.fill_(scheduled_rise(self.cfg["stairs"], update))
        if self.assist:
            end = self.assist["off"]
            self.help_scale.fill_(max(0., min(1., (end - update) / (end - self.assist["fade_from"]))))

    def help_push(self, j, action, guide):
        # Training opts in via schedule(). Never assist the 128 progression worlds.
        loaded = self.guided & j.support.all(1) & ~self.crossed & ~self.launched
        if "wheel" in self.assist:
            # Command-frame alignment and real contact prevent adding thrust
            # while turning, after liftoff or during edge recovery.
            loaded &= self.triggered & self.both_loaded & (j.xyz[:, 0] > .9 * self.speed)
            boost = loaded & ((j.phase == 1) | (j.phase == 2))
            error = (self.speed - self.approach_vx) / self.assist["speed_error_m_s"]
            wheels = action[:, 2::4]
            headroom = (1 - wheels.amax(1)).clamp_min(0)
            delta = self.help_scale * self.assist["wheel"] * error.clamp(0, 1)
            # Same additive torque on both sides preserves the actor's steering.
            self.wheel_delta.copy_(boost * delta.minimum(headroom))
            wheels.add_(self.wheel_delta[:, None])
        push = loaded & (j.phase == 2)
        self.help_used.copy_(push * self.help_scale)
        legs = (action[:, guide.slots] + self.help_used[:, None] * self.bias).clamp(-1, 1)
        action[:, guide.slots] = legs
        guide.command.copy_(legs * torch.where(legs < 0, guide.bounds[1], guide.bounds[0]))
        guide.strength.copy_(torch.where(self.guided, self.help_used, guide.strength))
        # Store the applied leg target before auto-reset clears the phase.
        if "wheel" not in self.assist:
            guide.demo[:, :4].copy_(legs)
            guide.demo[:, 5].copy_(-self.help_used)

    def drive(self, j, ids, heading):
        # The far bank is always east. Rotate the command, not the course.
        direction = torch.stack((heading.cos(), -heading.sin()), 1)
        target = self.speed[ids] if self.speeds is not None else self.cfg["speed"]
        speed = target * (~self.crossed[ids]).float()
        j.xyz[ids, :2] = torch.where(self.active[ids, None], direction * speed[:, None], j.xyz[ids, :2])

    def command(self, j, x, heading=None):
        if heading is not None:
            self.drive(j, slice(None), heading)
        cue = torch.full_like(self.cue, self.cfg["cue_m"])
        if "cue_lookahead_s" in self.cfg:
            # At 2 m/s a 320 ms preload uses 64 cm of approach.
            lead = (j.speed_avg - self.cfg["cue_speed_ref"]) * self.cfg["cue_lookahead_s"]
            cue += lead.clamp(-.05, .42)
            # Smooth changes in the approach speed. Only advance the cue during
            # acceleration, never delay it because of a brief braking correction.
            self.acceleration.lerp_((j.speed_avg - self.prev_speed) / self.dt, self.dt / (.1 + self.dt))
            self.prev_speed.copy_(j.speed_avg)
            extra = .5 * self.acceleration * self.cfg["cue_lookahead_s"] ** 2
            cue += extra.clamp(0., self.cfg.get("cue_accel_limit_m", 0.))
        if self.assist:
            cue += self.guided * self.help_scale * self.assist.get("extra_lead_m", 0.)
        self.cue.copy_(torch.where(self.triggered, self.cue, cue))
        self.triggered |= x >= -self.cue
        j.xyz[:, 2] = torch.where(self.active, torch.where(self.triggered & ~self.crossed, 1., .2), j.xyz[:, 2])

    def stop_reward(self, j, env, landed, safe):
        cfg = self.cfg["stop"]
        dt = env.step_dt
        # A controlled landing pays once even when the subsequent stop fails.
        first_landing = landed & safe & self.active & ~self.settled
        if self.step_id is not None:
            first_landing &= ~self.stairs | self.paid
        if self.landing_fraction:
            # A wheel touching the lip only starts the recovery window. Wait
            # for a controlled landing with both wheels on the far bank.
            j.terms["landing"] += first_landing * self.pending_timing / dt
            self.pending_timing.masked_fill_(first_landing, 0.)
        self.settled |= first_landing
        # The moving-jump task pays for travel. Replace that component once
        # both wheels have crossed so that running on cannot beat braking.
        j.terms["travel"].masked_fill_(self.active & self.crossed, 0.)
        contact = j.left & j.right
        braking = self.active & self.crossed & safe & contact
        if self.step_id is not None:
            # Rolling up is a valid ascent but never a landing event.
            self.settled |= self.stairs & braking & (j.phase == 0) & (j.tilt_cosine > .94) & (j.vz.abs() < .18)
        quiet = (braking & self.settled & (j.xy_speed <= cfg["speed"])
                 & (j.yaw_rate.abs() <= cfg["yaw_rate"]) & (j.vz.abs() < .18)
                 & (j.tilt_cosine > .94))
        old = self.hold.clone()
        self.hold.copy_(torch.where(quiet, old + dt, 0.))
        yaw = env.scene["robot"].data.heading_w
        angle = torch.atan2(yaw.sin(), yaw.cos()).abs()
        turning = self.active & ~self.triggered & contact
        # Signed differences cancel repeated turning and braking cycles.
        turn = turning * (self.bearing - angle) * cfg["turn_weight"]
        self.bearing.copy_(angle)
        speed = j.xy_speed + .2 * j.yaw_rate.abs()
        brake = (self.last_speed - speed) * cfg["brake_weight"]
        self.last_speed.copy_(speed)
        hold = (self.hold - old) * cfg["hold_weight"]
        cost = cfg["motion_cost"] * speed * dt
        bonus = first_landing * self.cfg.get("landing_bonus", 0.)
        j.terms["travel"] += (turn + braking * (brake - cost) + hold + bonus) / dt
        return quiet & (self.hold >= cfg["hold_s"] - 1e-5)

    def step(self, j, env, fall, gap, landed):
        dt = env.step_dt
        if hasattr(self, "wheel_delta"):
            self.approach_vx.copy_(env.scene["robot"].data.root_link_lin_vel_w[:, 0])
            self.both_loaded.copy_(j.left & j.right)
        x = env.sim.data.geom_xpos[:, j.wheels, 0] - env.scene.env_origins[:, :1]
        front, rear = x.amax(1), x.amin(1)
        distance = -front
        if self.step_id is not None:
            # Switch edges once, only on real two-wheel support. Crossing
            # above the tread in flight must not create another takeoff.
            on_tread = (self.stairs & ~self.second_step & ~self.crossed & ~fall
                        & (rear >= 0) & (front < self.tread)
                        & (gap.abs().amax(1) <= .012) & j.left & j.right)
            self.second_step |= on_tread
            self.paid.masked_fill_(on_tread, False)
            self.pending_timing.masked_fill_(on_tread, 0.)
            distance = self.second_step * self.tread - front
        self.edge_distance.copy_(distance.clamp_min(0))
        if self.cfg.get("substep_takeoff"):
            from .ditch_takeoff import takeoff_distance
            distance = takeoff_distance(self, distance)
        self.launch_distance.copy_(torch.where(j.departing, distance, self.launch_distance))
        if "runup_travel_scale" in self.cfg:
            # Keep braking, turn credit and negative costs at full strength.
            travel = j.terms["travel"]
            runup = self.active & ~self.crossed & ~self.launched
            travel.sub_(runup * travel.relu() * (1 - self.cfg["runup_travel_scale"]))
        # Both wheels must leave the near bank before crossing the lip.
        eligible = (distance >= 0) & (~self.second_step | (rear >= 0))
        self.launched = torch.where(j.departing, eligible, self.launched)
        self.launched &= ~getattr(j, "wheel_contact", j.left | j.right) | j.touchdown
        low = gap.amin(1)
        edge = self.cfg.get("edge")
        grace = torch.zeros_like(fall)
        if edge:
            near = (rear >= self.width - edge["reach_m"]) & (low >= -edge["drop_m"])
            start = (near & ~self.stairs & self.launched & ~self.crossed & ~fall & (self.edge_until == 0)
                     & (j.touchdown | (low < -.012)))
            self.edge_until.copy_(torch.where(start, j.age + edge["seconds"], self.edge_until))
            grace = near & (self.edge_until > 0) & (j.age <= self.edge_until + 1e-5)
        contact = (j.touchdown & self.launched) | (grace & (j.left | j.right))
        self.crossed |= ~self.stairs & contact & (rear >= self.width) & (low >= -.012)
        missed = ((front > 0) & ~self.launched) | j.touchdown | landed | (self.edge_until > 0)
        failed = fall | (j.age >= self.cfg.get("timeout_s", 8.))
        failed |= ~self.stairs & (((low < -.012) & ~grace) | (~self.crossed & ~grace & missed))
        if self.step_id is not None:
            # The first tread is solid ground. A rolling robot can touch it,
            # or land there and keep moving, without falling into a gap.
            y = env.sim.data.geom_xpos[:, j.wheels, 1] - env.scene.env_origins[:, 1:2]
            outside = (front > self.tread + 6.) | (rear < -6.) | (y.abs().amax(1) > 2.)
            failed |= self.stairs & outside
            on_top = (rear >= self.tread) & (gap.abs().amax(1) <= .012) & j.left & j.right
            self.crossed |= self.stairs & on_top & ~failed
            self.crossed &= ~self.stairs | (rear >= self.tread)
            # Rising onto a tread increases vertical speed even without
            # liftoff. Suppress the generic push reward until a real launch.
            push = j.terms["takeoff"]
            push.masked_fill_(self.stairs & ~self.confirmed & (push > 0), 0.)
        if self.landing_fraction:
            self.pending_timing.masked_fill_(failed | j.departing, 0.)
        safe = self.crossed & (rear >= self.width) & ~failed
        if self.step_id is not None:
            safe &= ~self.stairs | on_top
        won = self.stop_reward(j, env, landed, safe) if "stop" in self.cfg else landed & safe
        end = won | failed
        progress = torch.minimum(rear, self.width)
        gain = (progress - self.best).clamp(0, .06)
        self.best = torch.maximum(self.best, progress)
        j.terms["travel"] += self.active * (gain * self.cfg.get("progress_per_m", 5.) + won.float() * 20) / dt
        j.terms["failure"] -= (failed & ~fall & self.active).float() * 5 / dt
        if "flight" in self.cfg:
            self.flight_reward(j, env, gap, failed, won, gain)
        if self.gap_rewards is not None:
            self.gap_rewards.step(self, j, env, rear, gap, failed, landed)
        j.success = torch.where(self.active, won, j.success)
        current = self.step_height == self.target if self.stairs_only else (self.width == self.target) & ~self.stairs
        first = end & current & (self.result < 0)
        self.result.copy_(torch.where(first, won.float(), self.result))
        return end

    def flight_reward(self, j, env, gap, failed, won, gain):
        # Neither straightening on the bank nor rolling off it earns flight credit.
        w = self.cfg["flight"]
        dt = env.step_dt
        com = env.sim.data.subtree_com[:, j.base, 2]
        vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
        # Pay per new metre, so driving slowly for more steps doesn't help.
        approach = self.active & ~failed & ~self.launched & ~self.crossed & j.left & j.right
        target = self.speed if self.speeds is not None else self.cfg["speed"]
        match = (1 - (vx / target - 1).abs()).clamp_min(0)
        j.terms["travel"] += w["approach_weight"] * approach * gain * match.square() / dt
        if limit := self.cfg.get("overspeed"):
            # Only the ground approach is speed-limited. Extension can briefly
            # accelerate the base even while the wheels are slowing down.
            excess = ((vx - target - limit["margin_m_s"]) / limit["ramp_m_s"]).clamp(0, 1)
            pressure = approach * (j.phase < 2) * excess
            travel = j.terms["travel"]
            travel.sub_(pressure * (travel.relu() + limit["cost_per_s"] * excess))
        launch = self.active & j.departing & self.launched & ~failed
        self.lift_com.copy_(torch.where(launch, com, self.lift_com))
        self.launch_speed.copy_(torch.where(launch, vx, self.launch_speed))
        self.launch_vz.copy_(torch.where(launch, j.vz, self.launch_vz))
        airborne = self.active & self.launched & ~self.crossed & ~failed & ~getattr(j, "wheel_contact", j.left | j.right)
        for best, value in ((self.rise, com - self.lift_com), (self.clearance, gap.amin(1))):
            best.copy_(torch.where(airborne, torch.maximum(best, value), best))
        speed = (self.launch_speed / target).clamp(0, 1)
        thrust = (self.launch_vz / w["vz_m_s"]).clamp(0, 1)
        # Pay once at confirmed liftoff and once after a stable far-bank landing.
        confirmed = airborne & self.confirmed
        timing = 0.
        if "timely_bonus" in w:
            # Use wheel position at departure, not after flight confirmation.
            confirmed = confirmed & self.triggered & ~self.paid
            self.paid |= confirmed
            speed = (1 - (self.launch_speed / target - 1).abs()).clamp_min(0)
            distance = self.launch_distance
            if "ideal_departure_m" in w:
                # Leaving a small safety margin is preferable to waiting until
                # the wheel is on the lip. The base slows during leg extension.
                near, far = w["ideal_departure_m"]
                early = ((distance - far) / (w["edge_window_m"] - far)).clamp(0, 1)
                late = (1 - distance / near).clamp(0, 1) if near else 0.
                proximity = 1 - early - .25 * late
                ratio = self.launch_speed / target
                speed = torch.minimum(ratio / w["full_credit_speed_ratio"], 2 - ratio).clamp(0, 1)
            else:
                proximity = (1 - distance / w["edge_window_m"]).clamp(0, 1)
            timing = w["timely_bonus"] * proximity * speed * (distance >= 0)
            if self.landing_fraction:
                self.pending_timing.copy_(torch.where(confirmed, timing * self.landing_fraction, self.pending_timing))
                timing = timing * (1 - self.landing_fraction)
        elif self.step_id is not None:
            confirmed &= ~self.paid
            self.paid |= self.stairs & confirmed
        self.takeoff_stats += torch.stack((confirmed.sum(), (self.launch_speed * confirmed).sum(),
                                           (self.launch_vz * confirmed).sum()))
        j.terms["takeoff"] += confirmed * (timing + w["speed_weight"] * speed + w["thrust_weight"] * thrust) / dt
        quality = (w["clearance_weight"] * (self.clearance / w["clearance_m"]).clamp_max(1)
                   + w["rise_weight"] * (self.rise / w["rise_m"]).clamp_max(1))
        j.terms["apex"] += (won & self.active & (~self.stairs | self.paid)) * quality / dt

    def advance(self, *, promote=True):
        window = self.result[:self.probes]
        if (window < 0).any().item():
            return
        self.training_rate = window.mean().item()
        self.result.fill_(-1.)
        if self.solo_interval:
            print(f"[Ditch] PPO stops={self.training_rate:.1%} (diagnostic only)", flush=True)
            return
        self.rate = self.training_rate
        self.streak = self.streak + 1 if self.rate >= self.cfg["threshold"] else 0
        if promote and self.streak >= self.cfg["windows"] and self.level + 1 < len(self.cfg["widths_m"]):
            self.restore(self.level + 1, 0)
        course, dimension = ("Stairs", "rise") if self.stairs_only else ("Ditch", "width")
        print(f"[{course}] unassisted window={self.rate:.1%} next {dimension}={self.cfg['widths_m'][self.level]} m", flush=True)

    def observe_solo(self, report, updates):
        """Count each independent, full course evaluation at most once."""
        if not self.solo_interval or (self.last_solo and updates <= self.last_solo["updates"]):
            return False
        if not isinstance(report, dict):
            raise ValueError("Missing solo ditch evaluation")
        width = self.cfg["widths_m"][self.level]
        expected = dict(seed=SOLO_SEED, trials=SOLO_TRIALS, updates=updates, level=self.level,
                        width=width, assisted=False, deterministic=True)
        wins = report.get("successes")
        if (any(report.get(k) != v for k, v in expected.items())
                or type(wins) is not int or not 0 <= wins <= SOLO_TRIALS):
            raise ValueError("Incomplete or mismatched solo ditch evaluation")
        if self.last_solo and updates - self.last_solo["updates"] > self.solo_interval:
            self.streak = 0
        self.last_solo = dict(expected, successes=wins)
        self.rate = wins / SOLO_TRIALS
        self.streak = min(self.cfg["windows"], self.streak + 1) if self.rate >= self.cfg["threshold"] else 0
        passed = self.streak
        if passed >= self.cfg["windows"] and self.level + 1 < len(self.widths):
            self.restore(self.level + 1, 0)
            self.training_rate = -1.
        print(f"[Ditch solo] update={updates} width={width:.2f} m stops={wins}/{SOLO_TRIALS} "
              f"passed={passed}/{self.cfg['windows']} next width={self.cfg['widths_m'][self.level]:.2f} m",
              flush=True)
        return True

    def resume(self, meta):
        level, streak = meta["ditch_state"]
        if self.solo_interval:
            # Never transfer an old PPO streak into the independent gate.
            self.last_solo = meta.get("ditch_solo")
            if self.last_solo:
                self.rate = self.last_solo["successes"] / SOLO_TRIALS
            else:
                streak = 0
        self.restore(level, streak)

    def restore(self, level, streak):
        self.level, self.streak = level, streak
        self.current_level.fill_(level)
        self.distance.fill_(self.cfg["approach_m"][level])
        self.target.fill_(self.cfg["widths_m"][level])
        self.result.fill_(-1.)
