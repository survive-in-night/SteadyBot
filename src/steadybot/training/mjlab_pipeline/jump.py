"""Independent planar and vertical commands for the centre-mounted MIT robot."""

import math

import torch
from .hardware import BASE, LEGS, RADIUS, HALF_WIDTH, HEIGHT_OFFSET, SPEED
from .jump_skills import Skills, WEIGHTS
from .world_rng import uniform_batch

TERMS = (
    "height",
    "support",
    "reach",
    "wobble",
    "preload",
    "takeoff",
    "apex",
    "landing",
    "level",
    "travel",
    "effort",
    "spin",
    "drift",
    "failure",
)


def leg_ground_contact(env, pads=False):
    from .scenario_runtime import contact_count
    return contact_count(env, (
        "left_upper_link_geom", "left_lower_link_geom",
        "right_upper_link_geom", "right_lower_link_geom",
    ) + (("left_knee_pad", "right_knee_pad") if pads else ()), ("floor",)) > 0


def stair_support(env, wheels, course, contacts, latched):
    """Keep load-bearing tread contacts, excluding impacts against a vertical riser."""
    from .scenario_runtime import active_contacts
    c = env.sim.data.contact
    # MuJoCo's first frame axis points from geom 0 to geom 1.
    nz = c.frame.reshape(-1, 9)[:, 2]
    a, b = c.geom.unbind(1)
    floor = torch.where(nz > 0, a, b)
    wheel = torch.where(nz > 0, b, a)
    deck = (floor == course.near_id) | (floor == course.step_id) | (floor == course.far_id)
    right = wheel == wheels[1]
    valid = active_contacts(env) & deck & (nz.abs() > .5) & ((wheel == wheels[0]) | right)
    world = c.worldid.long()
    valid &= (world >= 0) & (world < env.num_envs)
    slot = world.clamp(0, env.num_envs - 1) * 2 + right.long()
    support = torch.zeros(2 * env.num_envs, device=env.device, dtype=torch.float32)
    support.scatter_add_(0, slot, valid.float())
    stairs = course.stairs[:, None]
    # Solver flicker can bridge a missing contact, never a wall-only impact.
    return (torch.where(stairs, support.view(-1, 2) > 0, contacts),
            latched & ~(stairs & contacts))


def stair_fall_height(actual, root_z, wheel_ground, stairs):
    # The body can overhang the next tread while the wheels are still below.
    # Only the low-root fallback changes. Shell corners use their own surfaces.
    return torch.where(stairs, root_z - wheel_ground.amin(1), actual)


def stance_angles(link_m, height):
    # Equal links, configured wheel radius and hip 50 mm above the base origin.
    hip = math.acos((height - HEIGHT_OFFSET) / (2 * link_m)) - math.radians(50)
    return hip, -2 * hip


def centered_spec(link_m=0.1, normal_height=None, dual=False, geometry="legacy",
                  knee_max_deg=26, wheel_limit_nm=None, base_mass_kg=None):
    from .robot import get_steadybot_spec

    from .robot import universal_spec
    spec = universal_spec(geometry) if dual else get_steadybot_spec()
    for side in ("left", "right"):
        if dual and wheel_limit_nm is not None:
            spec.actuator(side + "_wheel_motor").ctrlrange[:] = (-wheel_limit_nm, wheel_limit_nm)
        # MJCF uses degrees. The lower link starts at -100Р’В° relative to the thigh.
        spec.joint(side + "_knee_joint").range[1] = knee_max_deg
        spec.body(side + "_hip_roll_carrier").pos[2] = 0.05
        if dual and geometry == "offset_v2":
            spec.geom(side + "_knee_shaft").pos[2] = -link_m
        if link_m != 0.1:
            for part in ("upper", "lower"):
                body = spec.body(f"{side}_{part}_leg")
                body.ipos[2] = -link_m / 2
                # Fixed mass, lengthwise stretch: only transverse moments change.
                body.inertia[:2] += body.mass * (link_m**2 - 0.1**2) / 12
                spec.geom(f"{side}_{part}_link_geom").fromto[5] = -link_m
            spec.body(side + "_lower_leg").pos[2] = -link_m
            spec.body(side + "_wheel").pos[2] = -link_m
        if dual and geometry == "planar_v4":
            import mujoco
            pad = LEGS["knee_pad"]
            # Keep the original joint centers and inertials. Only one rounded
            # contact surface at the knee, with priority above the floor (2).
            spec.geom(side + "_upper_link_geom").fromto[5] = -link_m + pad["inset_m"]
            spec.geom(side + "_lower_link_geom").fromto[2] = -pad["inset_m"]
            spec.body(side + "_lower_leg").add_geom(
                name=side + "_knee_pad", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[LEGS["link_radius_m"], 0, 0], priority=3, mass=0.,
                friction=[pad["friction"], .004, .0001], solref=[.008, 1],
                solimp=[.92, .98, .002, .5, 2], rgba=[.23, .25, .28, 1.])
    if normal_height is None:
        normal_height = {0.1: 0.15356, 0.12: 0.17927, 0.14: 0.200}[link_m]
    spec.body("base").ipos[2] = .05 + BASE["com_from_hip_midpoint_m"][2]
    if base_mass_kg is not None:
        # Keep the original mass distribution and centre of gravity.
        base = spec.body("base")
        base.inertia[:] *= base_mass_kg / base.mass
        base.mass = base_mass_kg
    spec.body("base").pos[2] = normal_height
    return spec


def bound_xyz(xyz):
    xy = xyz[..., :2]
    xy = xy / xy.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.cat((xy, xyz[..., 2:3].clamp(0, 1)), -1)


def actor_command(env):
    if not hasattr(env,"jump"):
        return torch.zeros(env.num_envs,3,device=env.device)
    if hasattr(env, "velocity_sensors"):
        from .velocity import physical_command
        return physical_command(env)
    return policy_command(env.jump)


def obstacle_xy(xy, distance, enabled, config):
    """Encode planner range in the existing command radius during a jump cue."""
    far = (distance / config["span_m"]).clamp(0, 1)
    magnitude = 1. - (1. - config["edge_norm"]) * (1. - far)
    signal = xy * magnitude[:, None] / xy.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.where(enabled[:, None], signal, xy)


def policy_command(j):
    """Hide the requested jump height until push-off, including the idle history."""
    if "universal" in j.cfg:
        if hasattr(j, "ditch"):
            # Physical speed stays in the critic and rewards. Map the entire
            # ditch run-up range to the actor's unit disk before clipping.
            xy = j.xyz[:, :2]
            d = j.ditch
            scaled = torch.where(d.active[:, None], xy / d.command_scale[:, None], xy)
            if codec := d.cfg.get("range_command"):
                scaled = obstacle_xy(scaled, d.edge_distance, d.active & d.triggered & ~d.crossed, codec)
            return bound_xyz(torch.cat((scaled, j.xyz[:, 2:]), 1))
        return bound_xyz(j.xyz)
    common = j.cfg.get("common_preload_z")
    if common is None:
        return j.xyz
    z = j.xyz[:, 2]
    masked = torch.where((z > 0.5) & (j.phase != 2), common, z)
    return torch.cat((j.xyz[:, :2], masked[:, None]), 1)


def command(env, actor=False):
    if hasattr(env, "jump"):
        return policy_command(env.jump) if actor else env.jump.xyz
    return torch.zeros((env.num_envs, 3), device=env.device)


def reward(env, key):
    return env.jump.terms[key]


def reward_keys(params):
    extra = ("recovery",) if "recovery" in params.get("universal", {}) else ()
    return (
        (*TERMS[:-1], "height_error", "height_progress", "target", *extra, "failure")
        if "mix" in params
        else TERMS
    )


def configure(cfg, agent):
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg

    if not cfg.actions["torque"].mit_mode:
        raise ValueError("Jump requires MIT actuators")
    robot = cfg.scene.entities["robot"]
    from functools import partial

    params = cfg.commands["motion"].scenario_program["jump"]
    if "leg_speed_rad_s" in params:
        torque = cfg.actions["torque"]
        speed = params["leg_speed_rad_s"]
        torque.no_load_speed_rad_s = tuple(
            speed if name.endswith(("_hip_joint", "_knee_joint")) else limit
            for name, limit in zip(
                torque.actuator_names, torque.no_load_speed_rad_s, strict=True
            )
        )
        torque.push_kd = params["push_kd"]
    if "universal" in params:
        from .robot import OBSERVED_JOINT_NAMES, XmlActuatorCfg
        from dataclasses import replace
        cfg.events.pop("common_hip_roll",None)
        robot.articulation=replace(robot.articulation,actuators=(XmlActuatorCfg(target_names_expr=OBSERVED_JOINT_NAMES),))
        torque.actuator_names=OBSERVED_JOINT_NAMES
        # Both the drive envelope and MuJoCo enforce the output cap.
        from .mit import wheel_limit_nm
        wheel_limit = wheel_limit_nm(torque.mit_mode)
        limits = list(torque.torque_limits_nm)
        limits[2] = limits[6] = wheel_limit
        limits[7] = limits[3]
        torque.torque_limits_nm = tuple(limits)
        torque.no_load_speed_rad_s=(speed,speed,SPEED[2],speed)*2
        torque.push_kd=None
        wheel = params["universal"]["wheel"]
        direct = wheel.get("mode") == "torque"
        torque.wheel_torque = wheel if direct else None
        torque.wheel_velocity = None if direct else wheel
        torque.knee_max_deg = params["universal"].get("knee_max_deg", 26)
    robot.spec_fn = partial(
        centered_spec, params.get("link_m", 0.1), params["heights_m"][1], dual="universal" in params,
        geometry=params.get("universal", {}).get("geometry", "legacy"),
        knee_max_deg=params.get("universal", {}).get("knee_max_deg", LEGS["knee_max_deg"]),
        base_mass_kg=params.get("universal", {}).get("base_mass_kg"),
        wheel_limit_nm=wheel_limit if "universal" in params else None,
    )
    robot.init_state.pos = (0.0, 0.0, params["heights_m"][1])
    if "link_m" in params:
        hip, knee = stance_angles(params["link_m"], params["heights_m"][1])
        for side in ("left", "right"):
            robot.init_state.joint_pos[side + "_hip_joint"] = hip
            robot.init_state.joint_pos[side + "_knee_joint"] = knee
    cfg.terminations["collapse"].params["threshold_m"] = 0.025
    agent.actor.class_name = (
        "steadybot.training.mjlab_pipeline.transformer:SpatialPursuitTransformer"
    )
    for name, group in cfg.observations.items():
        group.terms["encoder_forward_speed"].params["forward_sign"] = 1.0
        if params.get("residual"):
            from .jump_residual import features

            group.terms["jump_phase_state"] = ObservationTermCfg(func=features)
        group.terms["travel_direction_xyz"] = ObservationTermCfg(
            func=command, params={"actor": name == "actor"}
        )
    cfg.rewards = {
        k: RewardTermCfg(func=reward, weight=1.0, params={"key": k})
        for k in reward_keys(params)
    }


def tilt_credit(cosine, enabled, curve):
    """Piecewise linear in degrees. Snap the end points in cosine space for FP32."""
    angle = torch.rad2deg(cosine.clamp(-1, 1).acos())
    fraction = torch.ones_like(angle)
    for (lo, start), (hi, end) in zip(curve, curve[1:]):
        fraction = fraction + (end - start) * ((angle - lo) / (hi - lo)).clamp(0, 1)
    blocked = enabled & (cosine <= math.cos(math.radians(curve[-1][0])))
    active = enabled & (cosine < math.cos(math.radians(curve[0][0])))
    return torch.where(active, fraction.clamp(0, 1), 1.).masked_fill(blocked, 0.), blocked


def guard_ground_rewards(terms, blocked, improving):
    """At the cutoff only actual recovery can offset the existing tilt costs."""
    for name in ("height", "support", "reach", "height_progress", "travel", "target"):
        value = terms[name]
        terms[name] = torch.where(blocked, value.clamp_max(0), value)
    terms["level"] = torch.where(blocked, terms["level"].clamp_max(-.05), terms["level"])
    recovery = terms["recovery"]
    terms["recovery"] = torch.where(blocked & ~improving, recovery.clamp_max(0), recovery)


def forward_pitch_guard(gravity, omega, enabled, cfg, extra=None):
    """Predict increasing pitch magnitude. Uphill relief applies only nose-down."""
    start = math.sin(math.radians(cfg["start_deg"]))
    if extra is not None:
        start = (cfg["start_deg"] + extra * (gravity[:, 0] > 0)).deg2rad().sin()
    limit = math.sin(math.radians(cfg["limit_deg"]))
    # The body-frame gravity derivative is -omega cross gravity.
    pitch = gravity[:, 0]
    derivative = omega[:, 2] * gravity[:, 1] - omega[:, 1] * gravity[:, 2]
    growing = (pitch.sign() * derivative).relu()
    pitch = pitch.abs()
    predicted = pitch + cfg["lookahead_s"] * growing
    # Fade prediction in just above the deadband to allow short balancing moves.
    excess = ((pitch - start) / (limit - start)).clamp(0, 1)
    risk = ((predicted - start) / (limit - start)).clamp(0, 1)
    risk = (excess + (risk - excess) * (4 * excess).clamp_max(1)) * enabled
    return cfg["max_cost"] * risk.square(), 1 - risk.square() * (3 - 2 * risk)


def oscillation_scale(cosine, pitch_rate, push, age, dt):
    # Relax smoothing during balance corrections and grounded takeoff.
    tilt = ((.9976 - cosine) / .0195).clamp(0, 1)
    rapid = ((pitch_rate.abs() - .4) / 1.1).clamp(0, 1)
    risk = torch.maximum(tilt, rapid)
    return torch.where(push, .1, 1 - .85 * risk) * (age > 2.5 * dt)


def axle_recovery(cfg, offset, previous, speed, old_speed, pitch, rate, both, valid, dt):
    # Signed potential: charge the full excursion, pay at most that much on
    # return. Spinning wheels without reducing the error earns nothing.
    error = (offset.abs() - .015).relu()
    prior = (previous.abs() - .015).relu()
    delta = (prior - error) / dt
    catch = ((speed - old_speed) * previous.sign() / (dt * cfg["accel_scale"])).clamp(0, 1)
    gain = delta.relu() * both * (.5 + .5 * catch)
    growth = (pitch.sign() * rate).clamp(0, 3) * ((pitch.abs() - .05234) / .2).clamp(0, 1)
    return valid * (cfg["center_weight"] * (gain + delta.clamp_max(0)) - cfg["growth_cost"] * growth)


def ground_motion(task, posture):
    from .jump_mix import DRIVE, MANEUVER, REACH, FOLLOW
    return posture & ((task == DRIVE) | (task == MANEUVER) | (task == REACH) | (task == FOLLOW))


def pitch_disturbance(j, heading, at, strength):
    """Apply a world-space moment about the robot's lateral axis."""
    cfg = j.moving_cfg
    active = (at >= 0) & (j.age >= at) & (j.age < at + cfg["push_duration_s"])
    active &= ground_motion(j.task, j.phase == 0) & (j.xyz[:, 2] <= .5)
    active &= (j.xyz[:, :2].norm(dim=1) > 0) & (~j.mix.goal_task | (j.mix.distance > .7))
    moment = active * (.5 + .5 * strength) * cfg["push_torque_nm"]
    return torch.stack((-moment * heading.sin(), moment * heading.cos(), moment * 0), 1)[:, None]


def moving_recovery(cfg, pitch, rate, prev_pitch, prev_rate, torque, valid, both, dt):
    """Pay decreases in the same risk charged on entry, never a bonus for rocking."""
    def risk(angle, derivative):
        excess = (angle.abs() - cfg["deadband"]).relu()
        # Smoothly suppress gyro noise at level, but retain early warning on approach.
        growth = (angle.sign() * derivative).clamp(0, 3)
        return excess + cfg["lookahead_s"] * growth * (excess / cfg["span"]).clamp_max(1)

    delta = risk(prev_pitch, prev_rate) - risk(pitch, rate)
    correcting = (prev_pitch * torque > 0) & both & valid
    # Discount unsupported / unassisted improvements only. Deterioration costs
    # the full amount, so a closed excursion cannot earn positive net credit.
    gain = delta.relu() * both * (1 - cfg["wheel_share"] * ~correcting)
    return (gain + delta.clamp_max(0)) * valid / dt, correcting


def balance_recovery(cfg, pitch, rate, prev_pitch, prev_rate, wheel_torque, valid, both, dt):
    """Signed change in pitch risk. Inputs are sin(pitch) and local gyro Y."""
    # A common wheel torque toward the lean can catch the body. Opposite
    # torques (steering) and unloaded wheels cannot earn wheel credit.
    direction = prev_pitch + cfg["lookahead_s"] * prev_rate
    correcting = (direction * wheel_torque > 0) & both & valid
    risk = ((direction.abs() - cfg["deadband"]) / cfg["span"]).clamp(0, 1)
    angle_gain = prev_pitch.abs() - pitch.abs()
    rate_gain = prev_rate.abs().clamp_max(3) - rate.abs().clamp_max(3)
    gain = cfg["angle"] * angle_gain + cfg["rate"] * rate_gain
    # Pay full progress only for supported corrections. Charge deterioration
    # in full so repeated rocking cannot collect a net bonus.
    assisted = correcting & (rate_gain > 0) & (risk > 0)
    reward = gain - cfg["wheel_share"] * gain.clamp_min(0) * ~assisted
    reward = torch.where(both, reward, reward.clamp_max(0))
    relief = risk * (correcting | ((angle_gain > 0) & both & valid))
    return reward * valid / dt, 1 - cfg["drift_relief"] * relief


def motion_cost(command, yaw_avg, speed_avg):
    # The rolling base must turn to align with a nonzero world-space XY target.
    # Allow yaw only in the useful direction and reduce the allowance near alignment.
    moving = command[:, :2].norm(dim=1) > 1e-5
    bearing = torch.atan2(command[:, 1], command[:, 0])
    turning = moving & (yaw_avg * bearing > 0)
    allowance = torch.where(turning, (2 * bearing.abs()).clamp_max(1.3), 0.0)
    # Keep a learning signal even for the 3-4 rad/s spins of early policies.
    excess = (yaw_avg.abs() - allowance - 0.15).clamp_min(0)
    spin = excess / (excess + 0.55)
    drift = ((speed_avg - 0.05) / 0.55).clamp(0, 1) * ~moving
    return spin, drift


def targets(z, cfg):
    low, normal, high = cfg["heights_m"]
    lo, hi = cfg["peak_m"]
    height = (
        low
        + (normal - low) * (z / 0.2).clamp(0, 1)
        + (high - normal) * ((z - 0.2) / 0.3).clamp(0, 1)
    )
    return height, torch.where(z > 0.5, lo + (hi - lo) * (2 * z - 1), 0.0)


def jump_accuracy(peak, goal):
    return (peak - goal).abs() / (0.015 + 0.25 * goal)


def landing_score(peak, goal, landed, want, course=None):
    if course is not None and course.gap_rewards is not None:
        goal, retained = course.gap_rewards.landing_goal(course, goal, landed)
        want = want | retained
    error = jump_accuracy(peak, goal)
    return goal, error, landed & want & (error <= 1)


def jump_height_bonus(peak, goal, summit, landed, max_height, weights):
    achieved = torch.minimum(peak.clamp_min(0), goal.clamp_min(0))
    height = weights["jump_height"] * achieved / max_height
    deficit = (goal - peak).clamp_min(0) / goal.clamp_min(1e-6)
    return 0.5 * height * (summit.float() + landed.float()) - weights["shortfall"] * deficit * landed


class Jump:
    def __init__(self, env, cfg):
        self.cfg = cfg
        if "ditch" in cfg.get("universal", {}):
            from .ditch import Ditch
            u = cfg["universal"]
            self.ditch = Ditch(env, dict(u["ditch"], fraction=u.get("mopd", {}).get("ditch_fraction", 1.)))
        self.skills = Skills()
        # Older saved scenarios have no tilt gate. Compare cosines on the GPU.
        self.tilt_cos = tuple(
            math.cos(math.radians(v)) for v in cfg.get("stand_tilt_deg", ())
        )
        self.w = WEIGHTS | cfg.get("weights", {})
        self.step = 0
        self.xyz = torch.zeros((env.num_envs, 3), device=env.device)
        zero = self.xyz[:, 0]
        self.keys = reward_keys(cfg)
        self.terms = {key: torch.zeros_like(zero) for key in self.keys}
        self.buffers = "yaw0 yaw_avg speed_avg age phase stable flight peak summit_paid start prev vz deadline air attempts wins impact landings launch_v rise depth push_best waiting slot_age old_height held trial_age reached trial_hit crouched returning timeout".split()
        weights2 = cfg.get("universal", {}).get("second_difference")
        self.smooth_weights = zero.new_tensor(weights2 * 2) if weights2 else None
        if weights2:
            self.command_history = zero.new_zeros((2, len(zero), 8))
            self.oscillation = zero.new_zeros((len(zero), 8))
            self.smooth_scale = zero.clone()
            self.smooth_cost = zero.clone()
        self.fall_on_body_contact = cfg.get("universal", {}).get("fall_on_body_contact", False)
        if self.fall_on_body_contact:
            shell = env.sim.mj_model.geom("robot/base_collision")
            self.shell_id = shell.id
            from itertools import product
            self.shell_corners = zero.new_tensor(list(product((-1, 1), repeat=3))) * zero.new_tensor(shell.size)
        self.forward_cfg = cfg.get("universal", {}).get("forward_pitch")
        self.tilt_curve = cfg.get("universal", {}).get("tilt_credit")
        if self.tilt_curve:
            self.buffers.append("previous_up")
            self.tilt_blocked = zero.bool()
        self.moving_cfg = cfg.get("universal", {}).get("moving_recovery")
        self.correcting = zero.bool()
        self.pitch_rate = torch.zeros_like(zero)
        self.yaw_rate = torch.zeros_like(zero)
        self.forward_cost = torch.zeros_like(zero)
        self.pitch_sine = torch.zeros_like(zero)
        self.uphill_cfg = cfg.get("universal", {}).get("uphill_balance")
        if self.uphill_cfg:
            self.uphill_grade = zero.clone()
            self.com_offset = zero.clone()
            self.com_target = zero.clone()
            self.com_reward = zero.clone()
            self.pitch_extra = zero.clone()
        self.slope_cfg = cfg.get("universal", {}).get("slope_alignment")
        if self.slope_cfg:
            self.slope_offsets = zero.new_tensor([[1, 0], [0, 1], [-1, 0], [0, -1]]) * self.slope_cfg["probe_m"]
            self.slope_cos = torch.ones_like(zero)
            self.slope_cost = torch.zeros_like(zero)
        self.recovery = cfg.get("universal", {}).get("recovery")
        if self.recovery:
            self.buffers.extend(["prev_pitch", "prev_rate"])
            if self.moving_cfg:
                if "center_weight" in self.moving_cfg:
                    self.buffers.extend(["prev_offset", "prev_spin"])
                    names = env.scene["robot"].joint_names
                    self.spin_ids = [names.index(side + "_wheel_joint") for side in ("left", "right")]
                self.motion_risk = dict(self.recovery, lookahead_s=self.forward_cfg["lookahead_s"])
            self.recovery_cos = math.cos(math.radians(self.recovery["cutoff_deg"]))
        for key in self.buffers:
            setattr(self, key, torch.zeros_like(zero))
        self.success = zero.bool()
        self.commanded = self.xyz.clone()
        self.interval = round(cfg.get("z_interval_s", 0) / env.step_dt)
        self.ticks = torch.zeros_like(zero, dtype=torch.long)
        self.applied_slot = self.ticks.clone()
        self.get_up = cfg.get("universal", {}).get("get_up")
        self.reserve_get_up = cfg.get("universal", {}).get("reserve_get_up_worlds", False)
        self.jump_groups = None
        if cfg.get("universal", {}).get("reserve_jump_worlds") and not hasattr(env, "paired_trials"):
            from .jump_mix import jump_groups, reserve_joint_reach
            self.jump_groups = jump_groups(torch.arange(len(zero), device=zero.device), len(zero),
                                           cfg["mix"]["percent"], self.get_up["jump_fraction"], self.reserve_get_up,
                                           world_fraction=self.get_up.get("world_fraction"))
            mopd = cfg["universal"].get("mopd", {})
            if mopd.get("joint_ppo"):
                reserve_joint_reach(self.jump_groups, self.ditch.count, mopd.get("reserve_reach_fraction_of_mix", 0.))
        self.rising = torch.zeros_like(self.ticks, dtype=torch.bool)
        self.rise_hold = zero.clone()
        self.rise_best = zero.clone()
        self.rise_best_hold = zero.clone()
        self.rise_side = zero.clone()
        self.rise_state = zero.new_zeros((len(zero), 9))
        (self.rise_start, self.rise_lift, self.rise_last_support, self.rise_attempts,
         self.rise_phase, self.rise_grace, self.rise_upright, self.rise_paid,
         self.rise_clear) = self.rise_state.unbind(1)
        self.rise_up = zero.clone()
        if self.get_up and "phases" in self.get_up:
            from .get_up import PHASES
            self.rise_table = zero.new_tensor([self.get_up["phases"][key] for key in PHASES])
            self.rise_robot = env.scene["robot"].data
        self.depth_paid = torch.zeros_like(self.ticks, dtype=torch.bool)
        if self.interval and hasattr(env, "max_episode_length"):
            slots = env.max_episode_length // self.interval + 1
            self.samples = zero.new_zeros((env.num_envs, slots, 4))
        self.counts = zero.new_zeros((2, 7))
        self.task = self.ticks.clone()
        self.dashboard = zero.new_zeros(13)
        self.dashboard[0] = 1
        self.dashboard[1:8] = -1
        self.episodes = zero.new_zeros(())
        self.base = env.sim.mj_model.body("robot/base").id
        if self.uphill_cfg:
            self.uphill_active = zero.bool()
            self.body_mass = float(env.sim.mj_model.body_subtreemass[self.base])
        self.manual = False
        self.wheels = [
            env.sim.mj_model.geom("robot/" + s + "_wheel_geom").id
            for s in ("left", "right")
        ]
        self.support = torch.zeros_like(self.xyz[:, :2], dtype=torch.bool)
        self.total = zero.new_zeros(3)
        self.guide = None
        self.mix = None
        if "mix" in cfg:
            from .jump_mix import MixedSkills, Exercises

            self.skills = MixedSkills(cfg["mix"]["percent"])
            self.mix = Exercises(self)
            self.counts = zero.new_zeros((2, 10))
            if cfg.get("residual"):
                from .jump_residual import Guide, AssistedSkills

                self.guide = Guide(self)
                if "universal" in cfg:
                    from .universal import Curriculum
                    self.skills = Curriculum(cfg["mix"]["percent"], cfg["universal"].get("focus"),
                                             cfg["universal"].get("reach_course"))
                else:
                    self.skills = AssistedSkills(cfg["mix"]["percent"])
                self.counts = zero.new_zeros(
                    (2, 15 if self.guide.pose is not None else 11)
                )

    @property
    def level(self):
        return self.skills.level

    @level.setter
    def level(self, value):
        self.skills.level = value

    def draw(self, sample):
        u, value, angle, speed = sample.unbind(1)
        task = torch.zeros_like(u, dtype=torch.long)
        threshold = 0
        for weight in self.skills.mix()[:-1]:
            threshold += weight
            task += (u >= threshold / 100).long()
        z = torch.where(task == 1, 0.19 * value, 0.2)
        z = torch.where(task == 2, 0.21 + 0.29 * value, z)
        z = torch.where(
            task >= 4, 0.51 + (0.14 if self.level == 3 else 0.49) * value, z
        )
        speed = (0.1 + 0.55 * speed) * ((task == 3) | (task == 5))
        angle = angle * math.tau
        return task, torch.stack((angle.cos() * speed, angle.sin() * speed, z), 1)

    def reset(self, env, ids, orientations=None):
        if self.guide is not None:
            self.guide.reset(ids)
        self.episodes += len(ids)
        self.rising[ids] = False
        self.rise_state[ids] = 0.
        self.rise_hold[ids] = self.rise_best_hold[ids] = self.rise_best[ids] = self.rise_up[ids] = 0.
        self.depth_paid[ids] = False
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
        if "universal" in self.cfg:
            if not hasattr(self,"solo"):
                self.solo=torch.zeros_like(self.samples[:,:,0],dtype=torch.bool)
            self.solo[ids]=uniform_batch(env,ids,env.steadybot_episode_counters[ids],8627,0.,1.,(self.samples.shape[1],))<self.cfg["imitation"]["solo"]
        for key in self.buffers:
            getattr(self, key)[ids] = 0
        if self.smooth_weights is not None:
            self.command_history[:, ids] = 0
            self.oscillation[ids] = 0
            self.smooth_cost[ids] = self.smooth_scale[ids] = 0
        self.support[ids] = False
        if self.uphill_cfg:
            self.uphill_active[ids] = False
        self.success[ids] = False

        self.old_height[ids] = self.cfg["heights_m"][1]
        sample = (
            self.samples[ids, 0]
            if self.interval
            else uniform_batch(
                env, ids, env.steadybot_episode_counters[ids], 8100, 0.0, 1.0, (4,)
            )
        )
        if self.mix is not None and not self.manual:
            from .jump_mix import sample_task

            from .map_spawn import warming_up

            if warming_up(env, self.cfg.get("universal", {})):
                self.task[ids] = 0
                self.commanded[ids, :2] = 0.
                self.commanded[ids, 2] = .2
            elif getattr(self, "evaluation", False):
                self.task[ids] = ids // 128
                if getattr(self, "get_up_probe", False):
                    self.rising[ids] = ids < 256
                    self.task[ids] = torch.where(ids < 256, 0, self.task[ids])
                if not hasattr(self, "_evaluation_cases"):
                    self._evaluation_cases = self.xyz.new_tensor([
                        [0,0,.2],[0,0,0],[0,0,.5],[.5,0,.2],[0,0,.8],
                        [.5,0,.8],[.5,0,.2],[0,0,.2],[0,0,.2],
                    ])
                self.commanded[ids] = self._evaluation_cases[self.task[ids]]
                if hasattr(self, "probe_z"):
                    jumps = (self.task[ids] == 4) | (self.task[ids] == 5)
                    self.commanded[ids, 2] = torch.where(jumps, self.probe_z, self.commanded[ids, 2])
            else:
                groups = None if self.jump_groups is None or hasattr(env, "paired_trials") else self.jump_groups[ids]
                self.task[ids], self.commanded[ids] = sample_task(
                    sample, self.skills.mix(), self.level, full_range="min_push_gain" in self.cfg,
                    groups=groups, get_up_fraction=self.get_up["jump_fraction"] if self.get_up and not self.reserve_get_up else 0.,
                )
                if self.cfg.get("universal", {}).get("moving_jump_reward") and hasattr(env, "ascent"):
                    uphill = env.ascent[ids] & (self.task[ids] == 5)
                    xy = self.commanded[ids, :2]
                    self.commanded[ids, 0] = torch.where(uphill, xy.norm(dim=1), xy[:, 0])
                    self.commanded[ids, 1] = torch.where(uphill, 0., xy[:, 1])
                if self.get_up:
                    if groups is None:
                        draw = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 8571, 0., 1.)
                        selected = ((self.task[ids] == 4) | (self.task[ids] == 5)) & (draw < self.get_up["jump_fraction"])
                    else:
                        from .jump_mix import GET_UP_GROUP
                        selected = (groups == GET_UP_GROUP) if self.reserve_get_up else ((groups < 0) & (self.task[ids] == 4))
                    self.rising[ids] = selected
                    self.task[ids] = torch.where(selected, 0, self.task[ids])
                    self.commanded[ids] = torch.where(selected[:, None], self.xyz.new_tensor([0., 0., .2]), self.commanded[ids])
            if hasattr(self, "ditch"):
                mask = self.ditch.active[ids]
                self.task[ids] = torch.where(mask, 5, self.task[ids])
                self.rising[ids] &= ~mask
                self.solo[ids] = True
                command = self.xyz.new_tensor([0., 0., .2]).expand(len(ids), 3).clone()
                command[:, 0] = self.ditch.speed[ids]
                self.commanded[ids] = torch.where(mask[:, None], command, self.commanded[ids])
            self.mix.reset(self, env, ids, orientations)
            if getattr(self,"evaluation",False):
                self.mix.period[ids]=3.
        else:
            self.task[ids], self.commanded[ids] = self.draw(sample)
        self.xyz[ids] = self.commanded[ids]
        if hasattr(self, "ditch"):
            self.ditch.drive(self, ids, self.ditch.heading[ids])

    def refresh_z(self):
        slot = (self.ticks // self.interval).clamp_max(self.samples.size(1) - 1)
        sample = self.samples.gather(1, slot[:, None, None].expand(-1, 1, 4)).squeeze(1)
        if self.mix is not None:
            return self.mix.schedule(self, slot, sample)
        # Condition the next task on the existing XY assignment. Avoid consecutive
        # neutral holds while keeping the stationary proportions in expectation.
        stand, crouch, extend, drive, jump, moving = self.skills.mix()
        u, v = sample[:, :2].unbind(1)
        stationary = stand + crouch + extend + jump
        previous = self.commanded[:, 2]
        neutral = torch.where(
            previous == 0.2, 0.0, min(1.0, stand / max(1, stationary - stand))
        )
        pick = (u - neutral) / (1 - neutral).clamp_min(1e-6) * (stationary - stand)
        task = torch.where(pick < crouch, 1, 2)
        task = torch.where(pick >= crouch + extend, 4, task)
        task = torch.where((u < neutral) | (self.level == 1), 0, task)
        drive_task = torch.where(u < moving / max(1, drive + moving), 5, 3)
        task = torch.where(self.commanded[:, :2].abs().sum(1) > 0, drive_task, task)
        z = torch.where(task == 1, 0.19 * v, 0.2)
        z = torch.where(task == 2, 0.21 + 0.29 * v, z)
        z = torch.where(task == 3, 0.17 + 0.06 * v, z)
        z = torch.where(task >= 4, 0.51 + (0.14 if self.level == 3 else 0.49) * v, z)
        command = torch.cat((self.commanded[:, :2], z[:, None]), 1)
        change = (slot > self.applied_slot) & (self.phase == 0)
        # When a crouch is followed by a stand, score the transition separately.
        returning = (self.task == 1) & (task == 0)
        self.crouched = torch.where(change, self.reached, self.crouched)
        self.returning = torch.where(change, returning.float(), self.returning)
        self.task = torch.where(change, task, self.task)
        self.commanded = torch.where(change[:, None], command, self.commanded)
        self.depth_paid &= ~change
        self.applied_slot = torch.where(change, slot, self.applied_slot)
        return change

    def update(self, env):
        from .scenario_runtime import contact_count

        d = env.scene["robot"].data
        dt = env.step_dt
        self.age += dt
        normal = self.cfg["heights_m"][1]
        if not self.manual:
            self.ticks += 1
            changed = self.ticks == 1
            if (self.interval and self.mix is not None
                    and self.cfg.get("universal", {}).get("focus") in ("reach_flat", "reach_terrain")):
                # Mix.schedule always returns false here. No slot transition
                # or per-slot clearing is possible in a fixed-target episode.
                changed = torch.zeros_like(self.task, dtype=torch.bool)
            elif self.interval:
                previous = self.commanded[:, 2].clone()
                changed = self.refresh_z()
                prior = targets(previous, self.cfg)[0]
                self.old_height = torch.where(
                    changed, torch.where(previous > 0.5, normal, prior), self.old_height
                )
                for key in (
                    "slot_age",
                    "held",
                    "trial_age",
                    "reached",
                    "trial_hit",
                    "waiting",
                ):
                    getattr(self, key).masked_fill_(changed, 0.0)
            self.xyz.copy_(self.commanded)
            # Turn the drive command inward near the boundary of the 28 m half-floor.
            x, y = (d.root_link_pos_w[:, :2] - (env.steadybot_episode_start_root_pos if "universal" in self.cfg else env.scene.env_origins)[:, :2]).unbind(1)
            c, s = d.heading_w.cos(), d.heading_w.sin()
            # Keep the sampled bearing fixed in the world. A body-fixed lateral
            # target would rotate along with the robot and never become aligned.
            self.yaw0 = torch.where((self.ticks == 1) | changed, d.heading_w, self.yaw0)
            angle = self.yaw0 - d.heading_w
            ux, uy = self.commanded[:, :2].unbind(1)
            self.xyz[:, 0] = ux * angle.cos() - uy * angle.sin()
            self.xyz[:, 1] = uy * angle.cos() + ux * angle.sin()
            radius = (x.square() + y.square()).sqrt()
            scale = -self.xyz[:, :2].norm(dim=1) / radius.clamp_min(1.0)
            inward = torch.stack((x * c + y * s, y * c - x * s), 1) * scale[:, None]
            self.xyz[:, :2] = torch.where(
                (radius > 23)[:, None], inward, self.xyz[:, :2]
            )
            if self.mix is not None:
                self.mix.commands(self, env, d, changed)
        if hasattr(self, "ditch"):
            self.ditch.command(self, d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0], d.heading_w)
        self.slot_age += dt
        self.trial_age += dt
        z = self.xyz[:, 2]
        want = z > 0.5
        target, self.goal = targets(z, self.cfg)
        blend = (self.slot_age / 0.6).clamp_max(1)
        self.height = torch.lerp(
            self.old_height, target, blend.square() * (3 - 2 * blend)
        )
        root_z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        self.actual = root_z
        com = env.sim.data.subtree_com[:, self.base, 2].clone()
        self.vz = torch.where(self.age > dt, (com - self.prev) / dt, 0.0)
        self.prev.copy_(com)
        self.left = contact_count(env, ("left_wheel_geom",), ("floor",)) > 0
        self.right = contact_count(env, ("right_wheel_geom",), ("floor",)) > 0
        self.wheel_contact = self.left | self.right
        sim = env.sim.data
        axis = (
            sim.geom_xmat[:, self.wheels].reshape(-1, 2, 9)[:, :, 8].abs().clamp_max(1)
        )
        bottom = (
            sim.geom_xpos[:, self.wheels, 2]
            - RADIUS * (1 - axis.square()).sqrt()
            - HALF_WIDTH * axis
        )
        gap = bottom - env.scene.env_origins[:, 2:3]
        if "universal" in self.cfg:
            from .universal import ground
            self.actual = root_z - ground(env, d.root_link_pos_w[:, :2])
            wheel_ground = ground(env, sim.geom_xpos[:, self.wheels, :2])
            gap -= wheel_ground
            at,angle,strength=env.push_schedule.unbind(1)
            force=((self.age>=at)&(self.age<at+.12))*(.5+.5*strength)*self.cfg["universal"]["push_n"]
            forces=torch.stack((force*angle.cos(),force*angle.sin(),force*0),1)[:,None]
            impulse = torch.zeros_like(forces)
            if self.moving_cfg and not self.manual and not getattr(self, "evaluation", False) and not getattr(env, "wheel_benchmark", False):
                impulse = pitch_disturbance(self, d.heading_w, at, strength)
            env.scene["robot"].write_external_wrench_to_sim(forces, impulse, body_ids=[0])
        # Latch physical contact across solver flicker, never across a clear gap.
        contacts = torch.stack((self.left, self.right), 1)
        latched = self.support & (gap <= .002)
        fall_height = self.actual
        if hasattr(self, "ditch") and self.ditch.step_id is not None:
            contacts, latched = stair_support(env, self.wheels, self.ditch, contacts, latched)
            self.left, self.right = contacts.unbind(1)
            fall_height = stair_fall_height(self.actual, root_z, wheel_ground, self.ditch.stairs)
        self.support = contacts | latched
        if "universal" in self.cfg and self.cfg["universal"]["wheel"].get("ki", 0):
            env.action_manager.get_term("torque").wheel_pi[:, :, 2].copy_(self.support)
        both = self.support.all(1)
        clear = ~self.wheel_contact & (gap > 0.002).all(1)
        gravity = d.projected_gravity_b
        fall = (gravity[:, 2] > -0.55) | (fall_height < 0.087)
        if self.fall_on_body_contact:
            # An uphill corner can support the robot while the base origin is still high.
            touching = contact_count(env, ("base_collision",), ("floor",)) > 0
            from .universal import ground
            rotation = sim.geom_xmat[:, self.shell_id].reshape(-1, 3, 3)
            corners = sim.geom_xpos[:, self.shell_id, None] + torch.matmul(
                self.shell_corners, rotation.transpose(1, 2)
            )
            terrain_z = ground(env, corners[..., :2]) + env.scene.env_origins[:, 2:3]
            clearance = (corners[..., 2] - terrain_z).amin(dim=1)
            # A folded knee can support the robot with every shell corner clear.
            leg_contact = leg_ground_contact(env, self.cfg.get("universal", {}).get("geometry") == "planar_v4")
            fall |= touching | leg_contact | (clearance <= 0)
            ids = getattr(env, "live_sample_ids", None)
            if ids is not None:
                # Preserve the measured trigger before the world is reset.
                self.live_fall = torch.stack((fall[ids], touching[ids], clearance[ids],
                    fall_height[ids], -gravity[ids, 2], self.age[ids], leg_contact[ids]), 1)
        if self.get_up:
            grounded = fall.clone()
            fall = torch.where(self.rising, self.age >= self.get_up["timeout_s"], fall)
        upright = gravity[:, 2] < -0.94
        still = both & upright & (self.vz.abs() < 0.18)
        self.stable = torch.where(still, self.stable + dt, 0.0)
        settled = self.stable >= self.cfg["settle_s"] - 1e-5
        # Phase 0: wait for support. Score skipped commands as failed trials too.
        wait = want & (self.phase == 0)
        begin = wait & settled & (self.age > 0.5)
        if hasattr(self, "ditch"):
            # A rolling approach needs even support, not a full landing hold.
            begin |= self.ditch.active & wait & (self.stable >= .10 - 1e-5) & (self.age > .5)
        self.waiting = torch.where(wait & ~begin, self.waiting + dt, 0.0)
        skipped = self.waiting >= 2.0 - 1e-5
        idle = wait & (self.slot_age > 0.5) & ~begin
        self.waiting.masked_fill_(skipped, 0.0)
        self.start = torch.where(begin, com, self.start)
        for key in (
            "impact",
            "peak",
            "summit_paid",
            "flight",
            "depth",
            "push_best",
            "air",
            "launch_v",
            "rise",
        ):
            getattr(self, key).masked_fill_(begin, 0.0)
        g = self.guide
        old_phase = self.phase
        if g is not None:
            g.begin(self, begin)
        self.deadline = torch.where(
            begin, self.age + (0.4 if g is not None else 0.24), self.deadline
        )
        self.phase = torch.where(begin, 1.0, self.phase)
        self.phase = torch.where(~want & (self.phase <= 2), 0.0, self.phase)
        crouch = self.phase == 1
        if g is not None:
            ready = (
                crouch
                & both
                & upright
                & (self.actual + self.cfg.get("preload_lookahead_s", 0.) * self.vz.clamp(-.65, 0.) <= .160)
                & (g.elapsed >= self.cfg.get("preload_min_s", .14))
                & ~begin
            )
            if hasattr(self, "ditch"):
                # A shallow dip can reverse between samples. Track the physical
                # thrust even when the 160 mm posture gate was never crossed.
                ready |= (self.ditch.active & crouch & upright & (self.vz > .12)
                          & (g.elapsed >= .08) & (both | clear) & ~begin)
            shallow = crouch & ~ready & (self.age >= self.deadline - 1e-5)
            self.deadline = torch.where(ready, self.age, self.deadline)
        else:
            ready = crouch & (self.age >= self.deadline)
        self.phase = torch.where(ready, 2.0, self.phase)
        preload = self.phase == 1
        push = self.phase == 2
        # Credit only improvements over the best depth/velocity of this attempt.
        low = self.cfg["heights_m"][0]
        depth = ((normal - self.actual) / (normal - low)).clamp(0, 1)
        prepare = (depth - self.depth).clamp_min(0) * preload * both * upright
        self.depth += prepare
        speed_limit = self.cfg.get("push_speed_m_s", 1.0)
        speed = self.vz.clamp(0, speed_limit)
        if "min_push_gain" in self.cfg:
            # A small jump should not collect extra credit for maximum speed.
            target_speed = (2 * 9.81 * self.goal).sqrt().clamp_max(speed_limit)
            speed = torch.minimum(speed, target_speed)
        thrust = (speed - self.push_best).clamp_min(0) * push * upright
        # A failed attempt cannot turn repeated bobbing into net credit.
        # Reserve the final half of thrust credit for actual liftoff.
        self.push_best += thrust
        self.air = torch.where(clear & (push | (self.phase == 3)), self.air + dt, 0.0)
        self.launch_v = torch.where(
            clear & push, torch.maximum(self.launch_v, self.vz), 0.0
        )
        self.rise = torch.where(
            clear & push, torch.maximum(self.rise, com - self.start), 0.0
        )
        launch = (
            push
            & (self.air >= 0.039)
            & (self.launch_v > 0.04)
            & (self.rise > 0.006)
            & upright
        )
        miss = push & ~launch & (self.age > self.deadline + self.cfg.get("thrust_timeout_s", .55))
        self.phase = torch.where(launch, 3.0, self.phase)
        flying = self.phase == 3
        self.peak = torch.where(launch, self.rise, self.peak)
        self.peak = torch.where(
            flying, torch.maximum(self.peak, com - self.start), self.peak
        )
        self.flight = torch.where(flying & clear, self.air, self.flight)
        touch = flying & self.wheel_contact
        summit = flying & ((self.vz <= 0) | touch) & (self.summit_paid == 0) & ~fall
        self.summit_paid.masked_fill_(summit, 1.0)
        self.impact = torch.where(flying & clear, (-self.vz).clamp_min(0), self.impact)
        self.phase = torch.where(touch, 4.0, self.phase)
        self.timeout = torch.where(touch, self.age + 2.0, self.timeout)
        if g is not None:
            g.lifted |= launch
            miss |= shallow | (push & ~launch & (self.age >= self.deadline + self.cfg.get("thrust_timeout_s", .55)))
            recovering = (self.phase == 4) & both & ~touch
            self.phase = torch.where(recovering, 5.0, self.phase)
            self.stable = torch.where(
                (self.phase == 5) & ((self.actual - normal).abs() > 0.015),
                0.0,
                self.stable,
            )
        self.stable = torch.where(touch | launch | miss, 0.0, self.stable)
        # Check the updated timer including the current height and touchdown.
        restored = self.stable >= self.cfg["settle_s"] - 1e-5
        landed = (self.phase == (5 if g is not None else 4)) & restored & ~touch & ~fall
        late = (self.phase >= 4) & ~landed & (self.age >= self.timeout)
        miss |= late
        if g is not None:
            g.reason.masked_fill_(miss, 2)
            g.reason.masked_fill_(shallow, 1)
            g.reason.masked_fill_(late, 3)
            g.reason.masked_fill_(skipped, 4)
            g.reason.masked_fill_(fall, 5)
        self.stable.masked_fill_(miss, 0.0)
        self.phase = torch.where(landed | miss, 0.0, self.phase)
        if g is not None:
            g.elapsed = torch.where(self.phase == old_phase, g.elapsed + dt, 0.0)
        reward_goal, height_error, good = landing_score(
            self.peak, self.goal, landed, want, getattr(self, "ditch", None)
        )
        self.attempts += begin.float()
        self.wins += good.float()
        self.landings += landed.float()
        self.height = torch.where(preload, low, self.height)
        self.height = torch.where(want & ~preload & ~push, normal, self.height)
        err = self.actual - self.height
        yaw = d.heading_w
        vx, vy = d.root_link_lin_vel_w[:, :2].unbind(1)
        dx = vx * yaw.cos() + vy * yaw.sin() - self.xyz[:, 0]
        dy = vy * yaw.cos() - vx * yaw.sin() - self.xyz[:, 1]
        tracking = dx.square() + dy.square()
        self.yaw_rate = d.root_link_ang_vel_w[:, 2]
        self.xy_speed = torch.sqrt(vx.square() + vy.square())
        # Smooth signed yaw and speed over 0.2 s to tolerate balancing corrections.
        alpha = 1 - math.exp(-dt / 0.2)
        self.yaw_avg.lerp_(self.yaw_rate, alpha)
        self.speed_avg.lerp_(self.xy_speed, alpha)
        spin, drift = motion_cost(self.xyz, self.yaw_avg, self.speed_avg)
        self.quiet = (self.yaw_avg.abs() <= 0.25) & (self.speed_avg <= 0.10)
        if "universal" in self.cfg:
            self.quiet = self.mix.quiet_motion(self.xy_speed, self.yaw_rate)
        posture = ~want & (self.phase == 0)
        stationary = posture & (self.xyz[:, :2].norm(dim=1) <= 1e-5)
        self.tilt_cosine = -gravity[:, 2]
        aligned = torch.ones_like(stationary)
        if self.tilt_cos:
            full, cutoff = self.tilt_cos
            # A large lean must not earn the one-off height bonus or mastery.
            aligned = ~stationary | (self.tilt_cosine >= (full + cutoff) / 2)
        pose_ok = (
            aligned
            & (self.quiet | (self.xyz[:, :2].norm(dim=1) > 0))
            & settled
            & (err.abs() <= 0.015)
            & (blend >= 1)
            & ~want
        )
        if self.mix is not None:
            tolerance = (0.2 * self.xyz[:, :2].norm(dim=1)).clamp_min(0.1)
            pose_ok &= stationary | (tracking <= tolerance.square())
        self.held = torch.where(pose_ok, self.held + dt, 0.0)
        reached = (self.held >= 1.0 - 1e-5) & (self.reached == 0)
        self.reached += reached.float()
        self.trial_hit.masked_fill_(self.held >= 1.0 - 1e-5, 1.0)
        self.success = torch.where(
            want, good if self.level >= 4 else landed, pose_ok & (tracking < 0.06)
        )
        self.fall = fall
        action = env.action_manager.action
        torque = env.action_manager.get_term("torque")._delivered_torque
        extra = None
        if self.uphill_cfg:
            from .uphill import measure, adjusted_tilt

            eligible = (ground_motion(self.task, posture) & both & ~fall & ~self.mix.brake
                        & (~self.mix.goal_task | (self.mix.distance > self.mix.radius))
                        & (self.xyz[:, 0] > self.xyz[:, 1].abs()))
            extra = measure(self, env, torch.stack((yaw.cos(), yaw.sin()), 1),
                            eligible, dx + self.xyz[:, 0])
            self.pitch_extra = extra
        w = self.w
        if self.recovery:
            stand = stationary & (self.task == 0)
            pitch = gravity[:, 0]
            rate = d.root_link_ang_vel_b[:, 1]
            recovery, factor = balance_recovery(
                self.recovery, pitch, rate, self.prev_pitch, self.prev_rate,
                (torque[:, 2] + torque[:, 6]) * 0.5,
                stand & (self.slot_age > dt) & ~fall, both, dt,
            )
            if self.moving_cfg:
                # Derivative of sin(pitch) in body coordinates, including yaw on a bank.
                omega = d.root_link_ang_vel_b
                self.pitch_rate = omega[:, 2] * gravity[:, 1] - omega[:, 1] * gravity[:, 2]
                moving = ground_motion(self.task, posture)
                change, self.correcting = moving_recovery(
                    self.motion_risk, pitch, self.pitch_rate, self.prev_pitch, self.prev_rate,
                    (torque[:, 2] + torque[:, 6]) * .5,
                    moving & (self.slot_age > dt) & ~fall, both, dt,
                )
                recovery = recovery + self.moving_cfg["weight"] * change
                if "center_weight" in self.moving_cfg:
                    if self.uphill_cfg:
                        # Keep the reference at the tire contact patch even during
                        # brief support loss, avoiding jumps between axle and ground.
                        offset = self.com_offset - self.com_target
                    else:
                        axle = sim.geom_xpos[:, self.wheels, :2].mean(1)
                        forward = torch.stack((yaw.cos(), yaw.sin()), 1)
                        offset = ((sim.subtree_com[:, self.base, :2] - axle) * forward).sum(1)
                    speed = d.joint_vel[:, self.spin_ids].mean(1)
                    recovery += axle_recovery(
                        self.moving_cfg, offset, self.prev_offset, speed, self.prev_spin,
                        pitch, self.pitch_rate, both, moving & (self.slot_age > dt) & ~fall, dt)
                    self.prev_offset.copy_(offset)
                    self.prev_spin.copy_(speed)
                rate = torch.where(moving, self.pitch_rate, rate)
            self.prev_pitch.copy_(pitch)
            self.prev_rate.copy_(rate)
            drift = drift * factor
        # Withhold passive credit for circling or driving through a stop command.
        credit = (1 - spin) * (1 - drift) * posture
        credit = torch.where(stationary, credit.pow(w["stand_credit_power"]), credit)
        if self.tilt_cos:
            if self.recovery:
                # The wider taper only affects reward, never the mastery test.
                cutoff = torch.where(stand, self.recovery_cos, cutoff)
            t = ((self.tilt_cosine - cutoff) / (full - cutoff)).clamp(0, 1)
            # Gate all passive positives together, keeping the tilt costs intact.
            credit = torch.where(
                stationary, credit * both * t.square() * (3 - 2 * t), credit
            )
        self.posture_credit = credit.masked_fill(fall, 0.0)
        self.roll_cost = (
            torch.where(stationary, w["stand_roll"], 6.0) * gravity[:, 1].square()
        )
        self.pitch_cost = (
            torch.where(stationary, w["stand_pitch"], w["moving_pitch"]) * gravity[:, 0].square()
        )
        reward_cos = self.tilt_cosine
        if self.uphill_cfg:
            reward_cos, effective = adjusted_tilt(
                gravity, extra, self.forward_cfg["start_deg"], self.tilt_curve[-1][0])
            reduced = w["moving_pitch"] * effective.square()
            self.pitch_cost = torch.where((extra > 0) & (gravity[:, 0] > 0)
                                          & (reward_cos > self.tilt_cosine), reduced, self.pitch_cost)
        if self.forward_cfg:
            self.pitch_sine = gravity[:, 0]
            self.forward_cost, self.mix.motion_credit = forward_pitch_guard(
                gravity, d.root_link_ang_vel_b, posture & ~fall, self.forward_cfg, extra
            )
            self.pitch_cost = self.pitch_cost + self.forward_cost
            if self.tilt_curve:
                self.mix.tilt_credit, self.tilt_blocked = tilt_credit(
                    reward_cos, posture & (old_phase == 0) & ~fall, self.tilt_curve
                )
                # Both limits apply to the same bonus, without multiplying them twice.
                self.mix.motion_credit = torch.minimum(self.mix.motion_credit, self.mix.tilt_credit)
        self.roll_cost.masked_fill_(fall, 0.0)
        self.pitch_cost.masked_fill_(fall, 0.0)
        wobble = (self.vz.abs() / 0.3).square().clamp_max(1)
        # Reward manager integrates rates once. Event bonuses are divided by dt.
        self.terms = dict(
            height=w["height"] * torch.exp(-(err / 0.022).square()) * credit * both,
            support=w["support"] * both * credit,
            reach=w["reach"]
            * reached
            * ((target - self.old_height).abs() > 0.001)
            / dt,
            wobble=-w["wobble"] * wobble * posture * (blend >= 1),
            preload=w["preload"] * prepare / dt,
            takeoff=(
                w["push"] * 0.5 * (thrust + self.push_best * launch)
                + w["launch"] * launch
                - w["miss"] * miss
            )
            / dt
            - w["idle"] * idle,
            apex=w["apex"]
            * (1.0 if self.level >= 4 or self.cfg.get("universal", {}).get("focus") == "jump_mix" else 0.2)
            * landed
            * torch.exp(-height_error.square())
            / dt
            + jump_height_bonus(
                self.peak, reward_goal, summit, landed, self.cfg["peak_m"][1], w
            ) / dt,
            landing=landed
            * (w["landing"] + w["soft"] / (1 + self.impact.square()))
            / dt,
            level=w["level"] * credit - self.roll_cost - self.pitch_cost,
            travel=w["travel"]
            * torch.exp(
                -tracking / torch.where(self.xyz[:, :2].norm(dim=1) > 0, 0.16, 0.01)
            )
            * credit
            - tracking.clamp_max(1) * want * (self.xyz[:, :2].norm(dim=1) > 0),
            effort=-self.cfg.get("universal",{}).get("effort",.01) * torque.square().mean(1)
            - self.cfg.get("universal",{}).get("action_rate",.04) * (action - env.action_manager.prev_action).square().mean(1),
            spin=-torch.where(stationary, w["stand_spin"], w["spin"]) * spin * ~flying,
            drift=-torch.where(stationary, w["stand_drift"], w["drift"])
            * drift
            * posture,
            failure=-fall.float() * w["fall"] / dt,
        )
        if self.mix is not None:
            velocity = torch.stack((dx, dy), 1) + self.xyz[:, :2]
            self.departing = push & clear & (self.air <= dt)
            self.touchdown = touch
            self.stable_landing = landed
            self.mix.reward(
                self,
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
            )
        if self.slope_cfg:
            from .universal import slope_cosine, slope_level_cost

            samples = getattr(self.mix, "slope_samples", None)
            self.slope_cos = slope_cosine(
                env, sim.geom_xpos[:, self.wheels, :2].mean(1), self.slope_offsets, samples
            )
            self.slope_cost = slope_level_cost(
                reward_cos, self.slope_cos, self.support.any(1) & posture & ~fall, self.slope_cfg
            )
            self.terms["level"] = self.terms["level"] - self.slope_cost
        if self.uphill_cfg:
            from .uphill import support_reward
            self.com_reward = support_reward(
                self.com_offset - self.com_target, self.uphill_grade, self.mix.terrain.along,
                self.mix.motion_credit, self.uphill_active, self.uphill_cfg)
            self.terms["level"] += self.com_reward
        if g is not None:
            # Progress is paid once per attempt. Flight credit is bounded by
            # time and withheld until both wheels have cleared the floor.
            joints = env.action_manager.get_term("torque")
            q = (
                joints._entity.data.joint_pos[:, joints._target_ids]
                if hasattr(joints, "_target_ids")
                else None
            )
            if q is not None:
                symmetric = torch.exp(-((q[:, 0:2] - q[:, 4:6]) / 0.15).square().sum(1))
                self.terms["preload"] *= symmetric
                if g.pose is not None:
                    pose = g.pose
                    pose.checks.copy_(
                        torch.stack(
                            (
                                err.abs() <= 0.015,
                                aligned,
                                self.speed_avg <= 0.1,
                                self.yaw_avg.abs() <= 0.25,
                                both,
                                settled,
                                blend >= 1,
                            ),
                            1,
                        )
                    )
                    holding = stationary & (z != 0.2)
                    self.terms["level"] -= 0.35 * holding * (1 - symmetric)
                    self.terms["effort"] -= (
                        0.25 * holding * (self.slot_age > dt) * pose.delta
                    )
                    self.terms["height"] += (
                        holding * credit * pose_ok * self.held.clamp_max(1) * 0.5
                    )
                    self.terms["reach"] += (
                        w["reach"] * reached * self.returning * self.crouched / dt
                    )
                tuck = torch.exp(-((q[:, 1] + q[:, 5]) * 0.5 + 0.30).square() / 0.04)
                self.terms["level"] += (
                    flying * clear * upright * tuck * symmetric * (self.flight < 0.4)
                )
            self.terms["landing"] -= (
                touch
                * (
                    self.impact.square().clamp_max(4)
                    + (gravity[:, 1].abs() + gravity[:, 0].abs())
                )
                * 0.25
                / dt
            )
            self.terms["takeoff"] -= skipped * w["miss"] / dt
        if self.recovery:
            self.terms["recovery"] = recovery
        if u:=self.cfg.get("universal"):
            if self.smooth_weights is not None:
                # Compare normalized policy actions before teacher intervention.
                now = action.tanh()
                last, older = self.command_history.unbind()
                self.oscillation = (now - 2 * last + older).abs() * (self.age > 2.5 * dt)[:, None]
                self.smooth_scale = oscillation_scale(self.tilt_cosine, self.pitch_rate, push, self.age, dt)
                if self.uphill_cfg:
                    terrain = self.mix.terrain
                    urgency = (torch.maximum(terrain.climb_delay, terrain.rollback_time) / .3).clamp(0, 1)
                    self.smooth_scale *= 1 - .8 * urgency * self.uphill_active
                self.smooth_cost = (self.oscillation.square() * self.smooth_weights).mean(1) * self.smooth_scale
                self.terms["effort"] -= self.smooth_cost
                older.copy_(last)
                last.copy_(now)
            self.terms["effort"]-=u["joint_speed"]*d.joint_vel.square().mean(1)
        if self.mix is not None and self.mix.height_mode != "all":
            # Pose assistance adds height and return bonuses after mix.reward().
            for name in ("height", "height_error", "height_progress", "reach"):
                self.terms[name] = self.terms[name].masked_fill(self.mix.ignore_height, 0.)
        if getattr(g, "jump_factor", 0.) > 0:
            solo = self.solo.gather(1, self.applied_slot[:, None]).squeeze(1)
            reached_depth = (solo & crouch & both & upright & ~fall & ~self.depth_paid
                             & (self.actual <= .160) & ((self.task == 4) | (self.task == 5)))
            self.terms["preload"] += w["preload"] * reached_depth / dt
            self.depth_paid |= reached_depth
        if self.tilt_curve:
            improving = (self.tilt_cosine > self.previous_up) & both & (self.slot_age > dt)
            guard_ground_rewards(self.terms, self.tilt_blocked, improving)
            self.previous_up.copy_(self.tilt_cosine)
        if self.get_up:
            from .get_up import score
            stood = score(self, grounded, gravity, both, dt, gap)
            if getattr(self, "get_up_probe", False):
                # Auto-reset clears success and hold time before wrapper.step returns.
                self.probe_stood = stood
            fall &= ~stood
            self.success = torch.where(self.rising, stood, self.success)
        if hasattr(self, "ditch"):
            self.ditch.confirmed = launch
            end = self.ditch.step(self, env, fall, gap, landed)
            if self.cfg["universal"].get("mopd", {}).get("joint_ppo") and not self.manual:
                # The ditch branch returns before the usual 480-step skill
                # counters. Exclude crossings from legacy jump statistics.
                attempts = want & (landed | miss | skipped | fall)
                if g is not None:
                    attempts |= landed | miss | (fall & (old_phase > 0))
                self.record(fall, attempts & ~self.ditch.active, landed, good, tracking, settled)
            resolved = self.ditch.active & end
            self.total += torch.stack(((resolved & self.success).sum(), resolved.sum(),
                                       (resolved & fall).sum()))
            for key in self.keys[:-1]:
                self.terms[key] = self.terms[key].masked_fill(fall, 0.0)
            return torch.where(self.ditch.active, end, fall | self.mix.finished | stood)
        for key in self.keys[:-1]:
            self.terms[key] = self.terms[key].masked_fill(fall, 0.0)
        resolved = want & (landed | miss | skipped | fall)
        if g is not None:
            resolved |= landed | miss | (fall & (old_phase > 0))
        self.total += torch.stack((good.sum(), resolved.sum(), fall.sum()))
        if not self.manual:
            self.record(fall, resolved, landed, good, tracking, settled)
            if self.mix is not None:
                # End remaining Stand trials together on the first post-warmup step.
                warm = self.cfg.get("universal", {}).get("map_spawn", {}).get("stand_updates")
                if warm and getattr(env, "ppo_updates", 0) >= warm and not getattr(self, "evaluation", False):
                    return fall | self.mix.finished | ((self.task == 0) & ~self.rising)
                return fall | self.mix.finished | (stood if self.get_up else False)
        return fall

    def record(self, fall, resolved, landed, good, tracking, settled):
        # Fixed-duration trials also count early falls; never sample only survivors.
        basic = ~self.rising & (self.task < 4) & ((self.trial_age >= 5.0 - 1e-4) | fall)
        returning = self.returning.bool()
        tests = [
            basic & (self.task == 0) & ~returning,
            basic & (self.task == 1),
            basic & (self.task == 2),
            basic & (self.task == 3),
            basic & returning,
            resolved,
            resolved,
        ]
        held = self.trial_hit.bool()
        if getattr(self, "evaluation", False):
            # Capture before the trial clock clears held on the 250th step.
            self.stand_pass = tests[0] & held & ~fall
        passed = [
            held,
            held,
            held,
            settled & (tracking < 0.06) & (self.yaw_avg.abs() <= 0.25),
            held & self.crouched.bool(),
            landed,
            good,
        ]
        if self.mix is not None:
            from .jump_mix import MANEUVER, REACH, FOLLOW

            m = self.mix
            passed[3] = m.tracked.bool()
            maneuver = (self.task == MANEUVER) & (
                (self.trial_age >= 5.0 - 1e-4) | fall | m.switched
            )
            tests.extend(
                (
                    maneuver,
                    m.finished & (self.task == REACH),
                    m.finished & (self.task == FOLLOW),
                )
            )
            passed.extend((m.segment_hit, m.passed, m.passed))
            if self.guide is not None:
                tests.append(resolved)
                passed.append(self.guide.lifted)
                pose = self.guide.pose
                if pose is not None:
                    for mask in (~pose.probe, pose.probe):
                        for kind in (1, 2):
                            tests.append(
                                basic
                                & (self.task == kind)
                                & (pose.kind == kind)
                                & mask
                                & (pose.level == self.skills.pose_levels[kind - 1] - 1)
                            )
                            passed.append(held)
            basic = basic | maneuver
            m.tracked.masked_fill_(basic, 0.0)
        self.counts += torch.stack(
            (
                torch.stack(
                    [
                        t & ok if i == 10 else t & ok & ~fall
                        for i, (t, ok) in enumerate(zip(tests, passed))
                    ]
                ),
                torch.stack(tests),
            )
        ).sum(2)
        if self.guide is not None:
            self.guide.lifted.masked_fill_(resolved, False)
        self.trial_age.masked_fill_(basic, 0.0)
        self.trial_hit.masked_fill_(basic, 0.0)
        self.held.masked_fill_(basic, 0.0)
        self.returning.masked_fill_(basic, 0.0)
        self.step += 1
        if self.step % 480 == 0:
            hits, trials = self.counts.tolist()
            self.skills.observe(hits, trials)
            if self.mix is not None:
                self.mix.report_course(self.skills)
            self.dashboard.copy_(
                self.xyz.new_tensor(
                    [self.level, *self.skills.rates, *self.skills.boost]
                )
            )
            self.counts.zero_()
