"""Flat-ground Stand and Walk tasks for the six-motor spring paws."""
import json
import math
from types import SimpleNamespace

import mjlab.tasks  # noqa: F401 - register before importing MJLab's simulator.
import mujoco as mj
import torch
from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict

from .hardware import LEGS, POWER, ROBOT, ROOT, SPEED, TORQUE
from .paw_model import PAW_CONFIG, SIDES, TOES, make_spec
from .universal_model import pack_body_imu


PROFILE = ROOT / "modes/universal_c/paws_training.json"
REWARD_NAMES = ("Upright", "Height", "Velocity", "Yaw rate", "Support", "Clearance",
                "Stand drift", "Slip", "Effort", "Action change", "Oscillation", "Body rocking",
                "Course", "Cross-track", "Line drift", "Overspeed", "Step", "Fall")
END_REASONS = ("None", "Time limit", "Body contact", "Excessive tilt", "Low body", "Invalid physics")


def pad_geometry(centres, rotations, half_sizes):
    """Signed distance of the lowest corner of each oriented box to z=0."""
    vertical = rotations[..., 2, :]
    offsets = -vertical.sign() * half_sizes
    return centres[..., 2] - (vertical.abs() * half_sizes).sum(-1), offsets


def pad_slip(centres, rotations, offsets, previous_xy, previous_axes, dt):
    """Track one material point through the step even when the lowest edge changes."""
    movement = centres[..., :2] - previous_xy
    rotation = rotations[..., :2, :] - previous_axes
    return (movement + (rotation * offsets.unsqueeze(-2)).sum(-1)).norm(dim=-1) / dt


def gait_parameters(speed, cfg):
    """Interpolate the reference within its calibrated range as the command ramps up."""
    low, high = cfg["pace_range_m_s"]
    pace = ((speed - low) / (high - low)).clamp(0, 1)

    def scale(key):
        slow, fast = cfg[key]
        return torch.where(speed > 0, slow + (fast - slow) * pace, 0.)

    return scale("frequency_range_hz"), scale("stride_range"), scale("roll_range")


def walking_reference(phase, elapsed, stride, roll, cfg, coefficients):
    """Scale the periodic part only. Keep the nominal support posture unchanged."""
    s, c = phase.sin(), phase.cos()
    basis = torch.stack((s, c, 2 * s * c, 2 * c.square() - 1), 1)
    ramp = (elapsed / cfg["rise_s"]).clamp(max=1)
    amplitude = torch.stack((stride, stride, roll, stride, stride, roll), 1)
    return (coefficients[0] + (basis @ coefficients[1:]) * amplitude) * ramp[:, None]


def route_coordinates(xy, route):
    """Signed distance along the course and to its left."""
    x, y = xy.unbind(1)
    c, s = route.unbind(1)
    return torch.stack((x * c + y * s, y * c - x * s), 1)


def world_coordinates(xy, route):
    x, y = xy.unbind(1)
    c, s = route.unbind(1)
    return torch.stack((x * c - y * s, x * s + y * c), 1)


def course_direction(lateral, cfg):
    """Desired course-relative direction back towards the line."""
    slope = (-lateral * cfg["cross_track_gain_per_m"]).clamp(
        -cfg["max_steer_tangent"], cfg["max_steer_tangent"])
    x = torch.rsqrt(1 + slope.square())
    return torch.stack((x, x * slope), 1)


def course_command(command, heading, guide):
    """The navigation controller supplies a local velocity request to the actor."""
    xy = command[:, :1] * route_coordinates(guide, heading)
    return torch.cat((xy, command[:, 2:3]), 1)


def rocking_cost(rates, walking, cfg):
    free = torch.where(walking, cfg["walk_rock_free_rad_s"], cfg["stand_rock_free_rad_s"])
    weight = torch.where(walking, cfg["walk_rock"], cfg["rock"])
    return weight * (rates.norm(dim=1) - free).relu().square()


def overspeed_cost(excess, cfg):
    """Bound the extra cost of sustained forward overspeed after the free margin."""
    relative = (excess - cfg["overspeed_free_m_s"]).relu() / cfg["overspeed_scale_m_s"]
    return cfg["overspeed"] * (1 - torch.exp(-relative.square()))


def scheduled_assist(gait, iteration):
    """Target weight, before slowing the fade for a struggling walker."""
    f = gait["fade"]
    start, middle, end = f["start_iteration"], f["middle_iteration"], f["end_iteration"]
    fraction = f["middle_fraction"]
    if not (0 <= start < middle < end and 0 < fraction < 1 and
            0 < f["min_speed_ratio"] <= 1 and 0 < f["min_steps_s"] < math.inf and
            0 <= f["recovery_per_update"] <= 1):
        raise ValueError("Invalid Walk assistance schedule")
    if iteration <= middle:
        progress = max(0, iteration - start) / (middle - start)
        return gait["reference_weight"] * (1 - (1 - fraction) * progress)
    if "accelerate_iteration" in f:
        pivot, weight = f["accelerate_iteration"], f["accelerate_fraction"]
        if not (middle < pivot < end and 0 < weight < fraction):
            raise ValueError("Invalid Walk assistance acceleration")
        if iteration < pivot:
            progress = (iteration - middle) / (pivot - middle)
            return gait["reference_weight"] * (fraction + (weight - fraction) * progress)
        middle, fraction = pivot, weight
    return gait["reference_weight"] * fraction * max(0, end - iteration) / (end - middle)


def next_assist(gait, iteration, current, forward, command, steps_s):
    """Limit each decrease to one scheduled step, including after a pause."""
    f = gait["fade"]
    if not gait["enabled"] or command <= 0 or iteration < f["start_iteration"]:
        return current
    quality = min(forward / (command * f["min_speed_ratio"]), steps_s / f["min_steps_s"])
    if quality < .7:
        return min(gait["reference_weight"], current + f["recovery_per_update"])
    if quality < 1:
        return current
    target = scheduled_assist(gait, iteration + 1)
    # Keep making up lost ground after the planned end, without a sudden cut.
    i = min(iteration, f["end_iteration"] - 1)
    drop = scheduled_assist(gait, i) - scheduled_assist(gait, i + 1)
    return min(current, max(target, current - drop))


def profile():
    return json.loads(PROFILE.read_text(encoding="utf-8"))


def curriculum(cfg, iteration):
    """The first walking update uses the configured initial speed."""
    if iteration <= cfg["stand_iterations"]:
        return "Stand", 0.0
    start = cfg["stand_iterations"] + 1
    t = min(1.0, (iteration - start) / max(1, cfg["full_speed_iteration"] - start))
    return "Walk", cfg["start_speed_m_s"] + (cfg["max_speed_m_s"] - cfg["start_speed_m_s"]) * t


def walk_speed(draw, stand_fraction, cap, slow=None):
    """Reuse the episode draw so Stand and the randomized course stay paired."""
    ratio = (draw - stand_fraction) / (1 - stand_fraction)
    if not slow or slow["fraction"] == 0:
        return cap * (.5 + .5 * ratio) * (ratio >= 0)
    fraction, low, split = slow["fraction"], slow["min_m_s"], slow["max_m_s"]
    speed = torch.where(ratio < fraction, low + (split - low) * ratio / fraction,
                        split + (cap - split) * (ratio - fraction) / (1 - fraction))
    return torch.where(ratio >= 0, speed, 0.)


def speed_assist(target, weight, slow):
    """Use the episode goal, never the temporary command during acceleration."""
    split = slow["max_m_s"]
    blend = ((target - split) / (slow["regular_assist_m_s"] - split)).clamp(0, 1)
    return weight - (1 - blend) * max(0., weight - slow["assist_cap"])


class NativeSim:
    """Small CPU reference runs using the native solver and identical controls."""

    def __init__(self, model, n):
        self.model = model
        self.worlds = [mj.MjData(model) for _ in range(n)]
        self.data = SimpleNamespace(**{
            name: torch.zeros(n, *getattr(self.worlds[0], name).shape)
            for name in ("qpos", "qvel", "ctrl", "sensordata", "geom_xpos", "geom_xmat")
        })

    def reset(self, ids):
        for i in ids.tolist():
            mj.mj_resetData(self.model, self.worlds[i])
            self.data.qpos[i].copy_(torch.from_numpy(self.worlds[i].qpos))
            self.data.qvel[i].zero_()
            self.data.ctrl[i].zero_()

    def _run(self, fn):
        for i, world in enumerate(self.worlds):
            for name in ("qpos", "qvel", "ctrl"):
                getattr(world, name)[:] = getattr(self.data, name)[i].numpy()
            fn(self.model, world)
            for name in ("qpos", "qvel", "sensordata", "geom_xpos", "geom_xmat"):
                getattr(self.data, name)[i].copy_(torch.from_numpy(getattr(world, name)))

    def step(self):
        self._run(mj.mj_step)

    def forward(self):
        self._run(mj.mj_forward)


class PawEnv:
    def __init__(self, cfg, device, iteration=1, *, paws_config=PAW_CONFIG):
        self.cfg, self.device = cfg, device
        self.num_envs = n = cfg["num_envs"]
        physics = cfg["physics"]
        self.substeps = physics["decimation"]
        self.dt = physics["timestep"]
        self.step_dt = self.dt * self.substeps
        self.episode_steps = round(cfg["curriculum"]["episode_seconds"] / self.step_dt)
        self.model = m = make_spec(config_path=paws_config).compile()
        opts = MujocoCfg(timestep=self.dt, iterations=physics["iterations"],
                         ls_iterations=physics["ls_iterations"], cone="elliptic")
        if device == "cpu":
            opts.apply(m)
            self.sim = NativeSim(m, n)
        else:
            import warp as wp
            from .physics import configure_physics

            wp.init()
            wp.set_device(device)
            wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(device)))
            spec = SimulationCfg(mujoco=opts, nconmax=physics["nconmax"], njmax=physics["njmax"])
            self.sim = Simulation(n, spec, m, device)
            configure_physics(self.sim)
        self.data = self.sim.data
        self.qpos = self.data.qpos[:]
        self.qvel = self.data.qvel[:]
        self.ctrl = self.data.ctrl[:]
        motors = m.actuator_trnid[:, 0]
        self.q_ids = torch.as_tensor(m.jnt_qposadr[motors], device=device)
        self.v_ids = torch.as_tensor(m.jnt_dofadr[motors], device=device)
        self.imu = torch.tensor([int(m.sensor(name).adr[0]) + j
                                 for name in ("imu_accel", "imu_gyro") for j in range(3)], device=device)
        pads = [m.geom(f"{s}_toe_{toe}_pad").id for s in SIDES for toe in TOES]
        self.pads = torch.tensor(pads, device=device)
        if any(m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX for i in pads):
            raise ValueError("Flat paw training requires box-shaped contact pads")
        self.pad_half = torch.tensor(m.geom_size[pads], dtype=torch.float, device=device)
        self.base = m.geom("base_collision").id
        self.half_box = torch.tensor(m.geom_size[self.base], dtype=torch.float, device=device)

        def tensor(values):
            return torch.tensor(values, dtype=torch.float, device=device)

        mit = ROBOT["mit_mode"]
        self.act = ROBOT["actuator"]
        self.kp, self.kd, kt = [tensor([mit[k][key] for k in ("hip", "knee", "roll")] * 2)
                                for key in ("kp", "kd", "kt_nm_a")]
        torque, self.speed, self.power = (tensor([a[0], a[1], a[3]] * 2) for a in (TORQUE, SPEED, POWER))
        self.limit = torch.minimum(torque, kt * mit["current_limit_a"])
        self.gain_var = mit["gain_variation"]
        self.range = torch.deg2rad(tensor(cfg["control"]["range_deg"] * 2))
        self.range[2::3].clamp_(max=self.act["hip_roll_soft_limit_rad"])
        self.lower, self.upper = tensor(m.jnt_range[motors]).T
        # Nominal spring preload in the MIT position target. No pose feedback from simulation.
        self.neutral = tensor([0., cfg["control"]["nominal_knee_torque_nm"], 0.] * 2) / self.kp
        self.lag = 1 - math.exp(-self.dt / max(self.act["response_time_s"], 1e-8))
        sensor = cfg["sensors"]
        self.imu_std = tensor([sensor["accel_noise"]] * 3 + [sensor["gyro_noise"]] * 3)
        self.bias_std = tensor([sensor["accel_bias"]] * 3 + [sensor["gyro_bias"]] * 3)

        def zeros(*shape):
            return torch.zeros(n, *shape, device=device)

        self.previous, self.older, self.bias, self.gains = (zeros(6) for _ in range(4))
        self.applied_action = zeros(6)
        gait = cfg["residual"]
        left = tensor(gait["harmonics"])
        for key in ("pace_range_m_s", "frequency_range_hz", "stride_range", "roll_range"):
            if len(gait[key]) != 2 or not all(math.isfinite(x) and x > 0 for x in gait[key]):
                raise ValueError(f"{key} must have two positive endpoints")
        if (left.shape != (5, 3) or not torch.isfinite(left).all() or gait["rise_s"] <= 0
                or gait["pace_range_m_s"][0] >= gait["pace_range_m_s"][1]
                or not gait["pitch_memory_s"] > 0 or not 0 <= gait["knee_trim_limit"] <= 1
                or not 0 <= gait["knee_trim_per_rad"] < math.inf
                or not 0 <= gait["steer_gain"] < math.inf or not 0 <= gait["steer_limit"] < 1
                or not 0 < gait["steer_alpha"] <= 1
                or not 0 <= gait["reference_weight"] <= 1 or gait["speed_gain"] < 0
                or not 0 <= gait.get("minimal_fraction", 0.) < 1
                or not 0 <= gait.get("minimal_weight", 0.) <= 1
                or not 0 < gait["correction_scale"] <= 1):
            raise ValueError("Invalid walking reference or correction scale")
        right = left.clone()
        right[1:3].neg_()
        right[:, 2].neg_()
        self.coefficients = torch.cat((left, right), 1)
        self.reference, self.policy, self.assist = zeros(6), zeros(6), zeros()
        # Spread the fixed cohort across contiguous world batches without
        # consuming any random numbers or changing the distribution of Stand.
        count = round(n * gait.get("minimal_fraction", 0.))
        self.env_ids = torch.arange(n, device=device)
        self.minimal_worlds = (self.env_ids * count) % n < count
        self.minimal = self.minimal_worlds.clone()
        self.teacher = zeros(6)
        self.correction = zeros()
        self.phase = zeros()
        self.gait_hz, self.stride_scale, self.roll_scale = zeros(), zeros(), zeros()
        self.pitch_rate, self.pitch_motion, self.knee_trim = zeros(), zeros(), zeros()
        self.steer_error, self.steer_filtered, self.steer = zeros(), zeros(), zeros()
        self.pitch_decay = math.exp(-self.step_dt / gait["pitch_memory_s"])
        self.mean_velocity = zeros(2)
        rewards = cfg["rewards"]
        for key in ("walk_velocity_window_s", "speed_tolerance_m_s", "lateral_tolerance_m_s",
                    "cross_track_scale_m", "line_drift_scale_m", "line_drift_window_s", "overspeed_scale_m_s"):
            if not math.isfinite(rewards[key]) or rewards[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("overspeed", "overspeed_free_m_s", "walk_rock", "walk_rock_free_rad_s"):
            if not 0 <= rewards[key] < math.inf:
                raise ValueError(f"{key} must be finite and nonnegative")
        self.velocity_alpha = 1 - math.exp(-self.step_dt / rewards["walk_velocity_window_s"])
        self.drift_alpha = 1 - math.exp(-self.step_dt / rewards["line_drift_window_s"])
        self.mean_cross_track = zeros()
        self.route = zeros(2)
        self.delay = [zeros(6) for _ in range(self.act["delay_steps"])]
        self.age = zeros().long()
        self.command = zeros(3)
        self.command[:, 2] = LEGS["heights_m"][1]
        self.walk_draw, self.radar_draw, self.score, self.reward = (zeros() for _ in range(4))
        self.target_speed = zeros()
        self.body_velocity, self.last_xy = zeros(3), zeros(6, 2)
        self.last_axes = zeros(6, 2, 3)
        self.target, self.requested, self.capacity = (zeros(6) for _ in range(3))
        self.episode = zeros().long()
        self.last_end = zeros(3)
        self.step_count = zeros().long()
        self.reward_parts, self.totals = zeros(len(REWARD_NAMES)), zeros(len(REWARD_NAMES))
        self.pad_speeds = zeros(6)
        self.command_used = zeros(3)
        self.oscillation = zeros(6)
        self.swing_time = zeros(2)
        self.last_landing = zeros().long()
        self.contacts = zeros(6).bool()
        self.set_iteration(iteration)
        self._reset(self.env_ids)
        self.sim.forward()
        self._state()
        self.last_xy.copy_(self.positions[:, :, :2])
        self.last_axes.copy_(self.pad_rotations[..., :2, :])

    def set_iteration(self, iteration, *, assistance=None):
        self.stage, self.speed_cap = curriculum(self.cfg["curriculum"], iteration)
        slow = self.cfg["curriculum"].get("slow_walk")
        self.slow_cfg = None
        if slow and iteration >= slow["start_iteration"] and self.stage == "Walk":
            if not (0 <= slow["fraction"] < 1 and 0 < slow["min_m_s"] < slow["max_m_s"]
                    < slow["regular_assist_m_s"] and 0 <= slow["assist_cap"] <= 1):
                raise ValueError("Invalid slow walking curriculum")
            if self.speed_cap >= slow["max_m_s"]:
                self.slow_cfg = slow
        gait = self.cfg["residual"]
        scheduled = scheduled_assist(gait, iteration)
        self.assistance = scheduled if assistance is None else float(assistance)
        if not 0 <= self.assistance <= 1:
            raise ValueError("Walk assistance must be between zero and one")

    def _reset(self, ids):
        self.sim.reset(ids)
        self.episode[ids] += 1
        count = len(ids)
        self.qvel[ids, :2] = self.cfg["control"]["start_velocity_m_s"] * torch.randn(count, 2, device=self.device)
        self.qvel[ids, 3:6] = self.cfg["control"]["start_angular_velocity_rad_s"] * torch.randn(count, 3, device=self.device)
        self.gains[ids] = 1 + self.gain_var * (2 * torch.rand(count, 6, device=self.device) - 1)
        self.bias[ids] = self.bias_std * torch.randn(count, 6, device=self.device)
        self.walk_draw[ids], self.radar_draw[ids] = torch.rand(2, count, device=self.device)
        curriculum_cfg = self.cfg["curriculum"]
        if self.stage == "Walk" and curriculum_cfg["random_course"]:
            # One line per episode. Rotate both the physical chassis and the
            # initial disturbance, leaving the body-frame angular rates alone.
            walking = self.walk_draw[ids] >= curriculum_cfg["stand_fraction"]
            yaw = (torch.rand(count, device=self.device) - .5) * math.tau * walking
            direction = torch.stack((yaw.cos(), yaw.sin()), 1)
            self.route[ids] = direction
            self.qpos[ids, 3] = (yaw * .5).cos()
            self.qpos[ids, 4:6] = 0.
            self.qpos[ids, 6] = (yaw * .5).sin()
            self.qvel[ids, :2] = world_coordinates(self.qvel[ids, :2], direction)
        else:
            self.route[ids, 0] = 1.
            self.route[ids, 1] = 0.
        self.command[ids, :2] = 0
        self.phase[ids] = self.cfg["residual"]["phase_rad"]
        for field in (self.age, self.score, self.reward, self.previous, self.older, self.swing_time,
                      self.applied_action, self.last_landing, self.step_count, self.reward_parts, self.totals,
                      self.requested, self.capacity, self.target, self.pad_speeds, self.command_used,
                      self.oscillation, self.reference, self.policy, self.assist, self.correction,
                      self.teacher, self.minimal, self.target_speed,
                      self.pitch_rate, self.pitch_motion, self.knee_trim,
                      self.steer_error, self.steer_filtered, self.steer,
                      self.mean_velocity, self.mean_cross_track, self.gait_hz, self.stride_scale,
                      self.roll_scale, *self.delay):
            field[ids] = 0
        self.command_used[ids] = self.command[ids]

    def _state(self):
        self.R = matrix_from_quat(self.qpos[:, 3:7])
        self.body_velocity.copy_(torch.bmm(self.qvel[:, None, :3], self.R).squeeze(1))
        # Body axes are for the sensors. The course stays fixed when the robot turns.
        self.heading = heading = torch.nn.functional.normalize(self.R[:, :2, 0], dim=1)
        self.horizontal = route_coordinates(self.qvel[:, :2], heading)
        self.route_heading = route_coordinates(heading, self.route)
        self.cross_track = route_coordinates(self.qpos[:, :2], self.route)[:, 1]
        self.aim = course_direction(self.cross_track, self.cfg["control"])
        self.guide = world_coordinates(self.aim, self.route)
        self.positions = self.data.geom_xpos[:, self.pads]
        self.pad_rotations = self.data.geom_xmat[:, self.pads].reshape(-1, 6, 3, 3)
        self.clearance, self.pad_offsets = pad_geometry(self.positions, self.pad_rotations, self.pad_half)
        self.contacts.copy_(self.clearance <= 0.0001)
        self.support = self.contacts.view(-1, 2, 3).any(-1)

    def observations(self):
        sensor = self.cfg["sensors"]
        imu = self.data.sensordata[:, self.imu] + self.bias + self.imu_std * torch.randn_like(self.bias)
        self.pitch_rate.copy_(imu[:, 4])
        q = self.qpos[:, self.q_ids] + sensor["encoder_angle_noise"] * torch.randn_like(self.previous)
        dq = self.qvel[:, self.v_ids] + sensor["encoder_speed_noise"] * torch.randn_like(self.previous)
        on = ((self.radar_draw >= sensor["radar_off_episodes"]) &
              (torch.rand_like(self.radar_draw) >= sensor["radar_dropout"])).float().unsqueeze(1)
        velocity = self.body_velocity[:, :2] + sensor["radar_noise"] * torch.randn_like(q[:, :2])
        radar = torch.cat((velocity * on, on), 1)
        local_command = course_command(self.command, self.heading, self.guide)
        self.steer_error.copy_(local_command[:, 1] / self.command[:, 0].clamp(min=.1))
        actor = pack_body_imu(imu, q, dq, self.previous, radar, local_command)
        critic = torch.cat((actor, self.body_velocity, self.R[:, 2], self.support.float(),
                            self.qpos[:, 2:3], self.qvel[:, 3:6]), 1)
        return TensorDict({"actor": actor, "critic": critic}, [self.num_envs], device=self.device)

    def _drive(self, target):
        a = self.act
        q, dq = self.qpos[:, self.q_ids], self.qvel[:, self.v_ids]
        err = target - q
        err = err.sign() * (err.abs() - a["backlash_rad"]).relu()
        demand = self.gains * (self.kp * err - self.kd * dq)
        speed = dq.abs()
        dry = a["coulomb_friction_nm"] + a["stribeck_friction_nm"] * torch.exp(
            -(speed / a["stribeck_speed_rad_s"]).square())
        demand = demand - a["viscous_friction_nm_s_rad"] * dq - dry * torch.tanh(dq * 20)
        voltage = 1 - a["battery_sag_fraction"] * (demand.abs() / self.limit).clamp(max=1).mean(1, keepdim=True)
        available = self.limit * (voltage - speed / self.speed).clamp(min=0)
        available = torch.minimum(available, self.power / speed.clamp(min=0.01))
        self.requested, self.capacity = demand, available
        increment = self.lag * (demand.clamp(-available, available) - self.ctrl)
        slew = a["max_slew_nm_s"] * self.dt
        self.ctrl.copy_((self.ctrl + increment.clamp(-slew, slew)).clamp(-available, available))
        self.sim.step()

    def _outcome(self, action):
        c = self.cfg["rewards"]
        forward = self.command[:, 0]
        walking = forward > 0
        upright = self.R[:, 2, 2]
        height = self.qpos[:, 2]
        v = route_coordinates(self.qvel[:, :2], self.route)
        # Lateral weight transfer reverses every half-cycle. Reward average
        # walking velocity while keeping instantaneous tracking during Stand.
        self.mean_velocity.lerp_(v, self.velocity_alpha)
        tolerance = c["speed_tolerance_m_s"] + c["speed_tolerance_ratio"] * forward
        # A small turn towards the line should earn credit during recovery.
        dx, dy = self.aim.unbind(1)
        speed_error = (self.mean_velocity[:, 0] - forward * dx) / tolerance
        lateral_error = (self.mean_velocity[:, 1] - forward * dy) / c["lateral_tolerance_m_s"]
        walk_track = speed_error.square() + lateral_error.square()
        course = 1 - (self.route_heading * self.aim).sum(1).clamp(-1, 1)
        deviation = (self.cross_track.abs() - c["cross_track_free_m"]).relu()
        # Average signed offset before taking its magnitude so alternating
        # support largely cancels. Release the extra cost on return to the line.
        self.mean_cross_track.lerp_(self.cross_track, self.drift_alpha)
        self.mean_cross_track.masked_fill_(~walking, 0.)
        persistent = (self.mean_cross_track * self.cross_track.sign() - c["cross_track_free_m"]).relu()
        persistent = torch.minimum(persistent, deviation)
        # Keep a gradient in the reward curve even far below the requested pace.
        # Compare with the commanded pace, without counting lateral weight transfer.
        excess_speed = (self.mean_velocity[:, 0] - forward).relu() * walking
        progress = (self.mean_velocity[:, 0] / forward.clamp(min=.1)).clamp(0, 1)
        speed_reward = torch.where(
            walking, c["walk_velocity"] * torch.exp(-walk_track) + c["progress"] * progress,
            c["velocity"] * torch.exp(-(v / .12).square().sum(1)))
        stand = torch.exp(-self.qpos[:, :2].square().sum(1) / .04)
        both = self.support.all(1)
        one = self.support[:, 0] ^ self.support[:, 1]
        self.pad_speeds = pad_slip(self.positions, self.pad_rotations, self.pad_offsets,
                                   self.last_xy, self.last_axes, self.step_dt) * self.contacts
        slip = self.pad_speeds.clamp(max=1).mean(1)
        clearance = self.clearance.view(-1, 2, 3).amin(2).amax(1)
        # A step must change the supporting leg. Bouncing on both feet or
        # repeatedly tapping the same paw cannot collect this bonus.
        landed = self.support & (self.swing_time > .08)
        side = landed[:, 0].long() - landed[:, 1].long()
        landing = (side != 0) & (side != self.last_landing)
        self.last_landing.copy_(torch.where(landing, side, self.last_landing))
        self.swing_time.copy_(torch.where(self.support, 0., self.swing_time + self.step_dt))
        reach = (clearance / .025).clamp(0, 1) * one * progress
        self.oscillation = (action - 2 * self.previous + self.older) * (self.age >= 3)[:, None]
        stepped = landing & walking
        self.step_count.add_(stepped)
        parts = torch.stack((
            c["upright"] * torch.exp(-16 * (1 - upright)),
            c["height"] * torch.exp(-((height - self.command[:, 2]) / .035).square()),
            speed_reward,
            c["yaw_rate"] * torch.exp(-self.qvel[:, 5].square() * 4),
            c["support"] * torch.where(walking, self.support.any(1), both).float(),
            c["swing_clearance"] * reach * walking,
            c["drift"] * stand * ~walking,
            -c["slip"] * slip,
            -c["effort"] * (self.ctrl / self.limit).square().sum(1),
            -c["action_change"] * (action - self.previous).square().sum(1),
            -c["oscillation"] * self.oscillation.square().sum(1),
            -rocking_cost(self.qvel[:, 3:5], walking, c),
            -c["course"] * (1 - torch.exp(-c["course_sharpness"] * course)) * walking,
            -c["cross_track"] * (1 - torch.exp(-(deviation / c["cross_track_scale_m"]).square())) * walking,
            -c["line_drift"] * (1 - torch.exp(-(persistent / c["line_drift_scale_m"]).square())) * walking,
            -overspeed_cost(excess_speed, c),
        ), 1) * self.step_dt
        self.reward_parts[:, :-2] = parts
        self.reward_parts[:, -2] = c["step"] * stepped * progress
        reward = self.reward_parts[:, :-1].sum(1)
        low = self.data.geom_xpos[:, self.base, 2] - (self.R[:, 2].abs() * self.half_box).sum(1)
        invalid = ~(torch.isfinite(self.qpos).all(1) & torch.isfinite(self.qvel).all(1) & torch.isfinite(reward))
        fall = (low <= 0) | (upright < .64) | (height < .125) | invalid
        self.reward_parts[:, :-1].masked_fill_(fall[:, None], 0.)
        self.reward_parts[:, -1] = -c["fall"] * fall.float()
        self.reward.copy_(torch.where(fall, -c["fall"], reward))
        self.totals.add_(self.reward_parts)
        self.score.add_(self.reward)
        self.end_code = torch.where(invalid, 5, torch.where(low <= 0, 2,
                                    torch.where(upright < .64, 3, torch.where(height < .125, 4, 1))))
        slow = walking & (self.target_speed <= self.slow_cfg["max_m_s"]) if self.slow_cfg else torch.zeros_like(walking)
        self.walk_stats = torch.stack((
            walking.sum(), (v[:, 0] * walking).nan_to_num().sum(), (one & walking).sum(),
            stepped.sum(), (self.pad_speeds.mean(1) * walking).nan_to_num().sum(),
            self.assist.sum(), (self.qvel[:, 3:5].square().sum(1) * walking).nan_to_num().sum(),
            (self.cross_track.abs() * walking).nan_to_num().sum(),
            (torch.atan2(self.route_heading[:, 1], self.route_heading[:, 0]).abs() * walking).nan_to_num().sum(),
            excess_speed.nan_to_num().sum(), (excess_speed > c["overspeed_free_m_s"]).sum(),
            (self.correction * walking).sum(),
            self.minimal.sum(), (v[:, 0] * self.minimal).nan_to_num().sum(),
            (stepped & self.minimal).sum(), (forward * self.minimal).sum(),
            (self.assist * self.minimal).sum(),
            slow.sum(), (v[:, 0] * slow).nan_to_num().sum(), (stepped & slow).sum(),
            (forward * slow).sum(), (self.assist * slow).sum(),
        ))
        return fall, invalid

    def compose(self, raw):
        # PPO stores the sampled raw action and its own log-probability. Only
        # the physical command and the previous-command sensor use the mixture.
        cfg = self.cfg["residual"]
        self.policy = raw.tanh()
        walking = self.command[:, 0] > 0
        self.minimal = walking & self.minimal_worlds
        if not cfg["enabled"] or self.stage == "Stand" or self.assistance == 0:
            self.reference.zero_()
            self.teacher.zero_()
            self.assist.zero_()
            self.correction.fill_(1)
            self.gait_hz.zero_()
            self.stride_scale.zero_()
            self.roll_scale.zero_()
            self.knee_trim.zero_()
            self.steer.zero_()
            return self.policy
        self.gait_hz, self.stride_scale, self.roll_scale = gait_parameters(self.command[:, 0], cfg)
        self.reference = walking_reference(
            self.phase, self.age * self.step_dt, self.stride_scale, self.roll_scale, cfg, self.coefficients,
        ) * walking[:, None]
        # A short memory of the measured body gyro compensates backward tipping
        # on short toes. Include the trim in the reference seen by diagnostics.
        limit = cfg["knee_trim_limit"]
        self.knee_trim = (cfg["knee_trim_per_rad"] * self.pitch_motion).clamp(-limit, limit) * walking
        self.reference[:, 1::3] += self.knee_trim[:, None]
        # Shorten the inside stride and lengthen the outside one. Keep the
        # postural offset, knee feedback and weight transfer symmetric.
        self.steer = (self.steer_filtered * cfg["steer_gain"]).clamp(
            -cfg["steer_limit"], cfg["steer_limit"]) * walking
        ramp = (self.age * self.step_dt / cfg["rise_s"]).clamp(max=1)
        nominal = self.coefficients[0, :2] * ramp[:, None]
        nominal[:, 1] += self.knee_trim
        self.reference[:, :2] -= (self.reference[:, :2] - nominal) * self.steer[:, None]
        self.reference[:, 3:5] += (self.reference[:, 3:5] - nominal) * self.steer[:, None]
        # This is the independent command to learn, before sampling noise,
        # assistance scaling, action delay or a possible episode reset.
        self.teacher = self.reference.clamp(-1, 1)
        regular = self.assistance
        if self.slow_cfg:
            regular = speed_assist(self.target_speed, regular, self.slow_cfg)
        self.assist = walking.float() * regular
        self.assist = torch.where(self.minimal, self.assist.clamp_max(cfg.get("minimal_weight", 0.)), self.assist)
        # Fade the entire reference, including steering and gyro trim. Restore
        # the policy's full range continuously as the reference disappears.
        excess = (self.command[:, 0] - cfg["speed_m_s"]).relu()
        scale = (cfg["correction_scale"] + cfg["speed_gain"] * excess).clamp(max=1)
        self.correction = (1 - self.assist) + self.assist * scale
        return (self.reference * self.assist[:, None] + self.policy * self.correction[:, None]).clamp(-1, 1)

    def step(self, raw):
        # Use the same noisy packet as the policy. Repeated observation or
        # compose calls must not advance the integration clock.
        self.pitch_motion.mul_(self.pitch_decay).add_(self.step_dt * self.pitch_rate).clamp_(-.25, .25)
        self.pitch_motion.masked_fill_(self.command[:, 0] <= 0, 0.)
        self.steer_filtered.lerp_(self.steer_error, self.cfg["residual"]["steer_alpha"])
        self.steer_filtered.masked_fill_(self.command[:, 0] <= 0, 0.)
        action = self.compose(raw)
        # Integrate frequency once per applied control interval. Multiplying
        # age by the changing frequency would skip phases during acceleration.
        self.phase.add_(self.gait_hz, alpha=math.tau * self.step_dt).remainder_(math.tau)
        self.delay.append(action)
        drive = self.delay.pop(0)
        drive = torch.where(drive.abs() >= self.act["dead_zone"], drive, 0.)
        self.applied_action.copy_(drive)
        self.target = (self.neutral + self.range * drive).clamp(self.lower, self.upper)
        self.command_used.copy_(self.command)
        for _ in range(self.substeps):
            self._drive(self.target)
        self.sim.forward()
        self._state()
        self.age.add_(1)
        fall, invalid = self._outcome(action)
        timeout = (self.age >= self.episode_steps) & ~fall
        done = fall | timeout
        # Capture physical outcomes before individual worlds are reset.
        stats = torch.stack((self.reward.sum(), done.sum(), timeout.sum(), self.support.all(1).sum(),
                             (self.qvel[:, :2] * self.route).sum(1).nan_to_num().sum(), self.command[:, 0].sum(),
                             self.qpos[:, 2].nan_to_num().sum()))
        self.older.copy_(self.previous)
        self.previous.copy_(action)
        self.bias.add_(torch.randn_like(self.bias), alpha=self.cfg["sensors"]["imu_drift_per_sqrt_s"] * math.sqrt(self.step_dt))
        rewards = self.reward.clone()
        ids = done.nonzero(as_tuple=True)[0]
        if len(ids):
            self.last_end[ids] = torch.stack((self.end_code[ids].float(), self.age[ids] * self.step_dt,
                                              self.score[ids]), 1)
            self._reset(ids)
            self.sim.forward()
            self._state()
        self.last_xy.copy_(self.positions[:, :, :2])
        self.last_axes.copy_(self.pad_rotations[..., :2, :])
        cfg = self.cfg["curriculum"]
        self.target_speed = walk_speed(self.walk_draw, cfg["stand_fraction"], self.speed_cap, self.slow_cfg)
        self.command[:, 0] = torch.minimum(self.target_speed, self.age * self.step_dt * cfg["acceleration_m_s2"])
        return self.observations(), rewards, done, {
            "time_outs": timeout, "invalid_physics": invalid, "paw_stats": stats, "walk_stats": self.walk_stats,
        }
