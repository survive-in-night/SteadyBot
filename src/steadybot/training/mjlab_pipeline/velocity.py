"""Body velocity supervision and the separately versioned hardware observation contract."""

from .hardware import RADIUS
import math
import torch

DEFAULTS = dict(
    enabled=False,
    mode="off",
    hidden_dims=[64, 32],
    activation="silu",
    loss_type="mse",
    loss_coef=0.1,
    detach_velocity_for_actor=True,
    normalize_targets=True,
    coordinate_frame="body",
    log_metrics=True,
)
TERMS = (
    ("gyro", 3),
    ("accelerometer", 3),
    ("imu_gravity", 3),
    ("joint_position", 8),
    ("joint_velocity", 8),
    ("active_joint_mask", 8),
    ("motor_current", 8),
    ("encoder_forward_speed", 1),
    ("previous_requested_action", 8),
    ("estimated_phase", 6),
    ("phase_time", 1),
    ("wheel_contacts", 2),
    ("leg_lengths", 2),
    ("travel_direction_xyz", 3),
)
LEGACY = [
    "gyro",
    "accelerometer",
    "projected_gravity",
    "joint_position",
    "joint_velocity",
    "active_joint_mask",
    "previous_applied_action",
    "encoder_forward_speed",
    "previous_requested_action",
    "jump_phase_state",
    "travel_direction_xyz",
]


def settings(overlay):
    raw = overlay.get("velocity_estimation", {})
    profile = overlay.get("observations", {}).get("sensor_profile")
    if (
        not isinstance(raw, dict)
        or set(raw) - set(DEFAULTS)
        or profile not in (None, "physical_v1","universal_60")
    ):
        raise ValueError("Invalid velocity_estimation or sensor profile")
    cfg = DEFAULTS | raw
    dims = cfg["hidden_dims"]
    if (
        cfg["mode"] not in ("off", "auxiliary", "auxiliary_with_actor")
        or cfg["enabled"] != (cfg["mode"] != "off")
        or any(
            type(cfg[k]) is not bool
            for k in (
                "enabled",
                "normalize_targets",
                "detach_velocity_for_actor",
                "log_metrics",
            )
        )
        or any(
            cfg[k] != DEFAULTS[k]
            for k in ("activation", "loss_type", "coordinate_frame")
        )
        or type(cfg["loss_coef"]) not in (int, float)
        or not math.isfinite(cfg["loss_coef"])
        or cfg["loss_coef"] < 0
        or not isinstance(dims, list)
        or len(dims) != 2
        or any(type(d) is not int or d <= 0 for d in dims)
        or (cfg["enabled"] and not profile)
    ):
        raise ValueError(
            "Invalid velocity_estimation settings; enabled modes require physical_v1"
        )
    return cfg


def configure(env, overlay):
    from mjlab.managers.observation_manager import ObservationTermCfg

    cfg = settings(overlay)
    if not overlay.get("observations", {}).get("sensor_profile"):
        return
    motion = env.commands["motion"]
    program = motion.scenario_program or {}
    actor = env.observations["actor"]
    if (
        not program.get("jump", {}).get("residual")
        or not env.actions["torque"].mit_mode
        or list(actor.terms) != LEGACY
    ):
        raise ValueError(
            "physical_v1 requires the residual XYZ Jump MIT observation layout"
        )
    motion.velocity_estimation = cfg
    if (overlay["observations"]["sensor_profile"]=="universal_60") != ("universal" in program["jump"]):
        raise ValueError("Universal C requires the universal_60 sensor profile and matching mechanics")
    if "universal" in program["jump"]:
        from .universal import sensors
        from .jump import actor_command
        actor.terms={"hardware":ObservationTermCfg(func=sensors),"travel_direction_xyz":ObservationTermCfg(func=actor_command)}
        return
    actor.terms = {
        "physical_v1": ObservationTermCfg(func=physical_observation),
        "travel_direction_xyz": ObservationTermCfg(func=physical_command),
    }


class Sensors:
    """One update per control sample. No simulation pose, motion or reward flags."""

    def __init__(self, like):
        self.gravity = torch.zeros_like(like)
        self.gravity[:, 2] = -1
        self.phase = torch.zeros_like(like[:, 0], dtype=torch.long)
        self.seconds = torch.zeros_like(like[:, 0])
        self.last = torch.full_like(self.phase, -1)
        self.codes = torch.arange(6, device=like.device)

    def update(self, gyro, accel, contacts, lengths, z, step, dt):
        fresh = (self.last != step) | (step == 0)
        reset = step == 0
        predicted = self.gravity + dt * torch.linalg.cross(self.gravity, gyro)
        norm = accel.norm(dim=-1, keepdim=True)
        measured = -accel / norm.clamp_min(1e-5)
        down = torch.zeros_like(predicted)
        down[:, 2] = -1
        reliable = (norm - 9.81).abs() < 1.5
        corrected = torch.where(
            reliable, torch.lerp(predicted, measured, 0.04), predicted
        )
        corrected = torch.where(
            reset[:, None], torch.where(reliable, measured, down), corrected
        )
        self.gravity.copy_(
            torch.where(
                fresh[:, None],
                torch.nn.functional.normalize(corrected, dim=1),
                self.gravity,
            )
        )
        phase = self.phase
        t = self.seconds
        both = contacts.all(1)
        either = contacts.any(1)
        # Match the physical sequence using only encoder geometry and switches.
        nxt = torch.where((phase == 0) & both & (t >= 0.3), 1, phase)
        ready = both & (lengths.mean(1) + 0.025 <= 0.160) & (t >= 0.14)
        nxt = torch.where(
            phase == 1, torch.where(ready, 2, torch.where(t >= 0.4, 0, 1)), nxt
        )
        nxt = torch.where(
            phase == 2, torch.where(~either, 3, torch.where(t >= 0.55, 0, 2)), nxt
        )
        nxt = torch.where((phase == 3) & either, 4, nxt)
        nxt = torch.where((phase == 4) & both, 5, nxt)
        nxt = torch.where((phase == 5) & both & (t >= 0.3), 0, nxt)
        nxt = torch.where(reset | (z <= 0.5), 0, nxt)
        self.seconds.copy_(
            torch.where(fresh, torch.where(reset | (nxt != phase), 0.0, t + dt), t)
        )
        self.phase.copy_(torch.where(fresh, nxt, phase))
        self.last.copy_(step)
        return torch.cat(
            (
                self.gravity,
                (self.phase[:, None] == self.codes).float(),
                self.seconds[:, None].clamp_max(1),
            ),
            1,
        )


def physical_command(env):
    if not hasattr(env, "jump"):
        return torch.zeros(env.num_envs, 3, device=env.device)
    return command_vector(
        env.jump.xyz, env.velocity_sensors.phase, env.jump.cfg.get("common_preload_z")
    )


def command_vector(xyz, phase, common):
    from .jump import bound_xyz

    xyz = bound_xyz(xyz)
    if common is None:
        return xyz
    z = xyz[:, 2]
    return torch.cat(
        (xyz[:, :2], torch.where((z > 0.5) & (phase != 2), common, z)[:, None]), 1
    )


def physical_observation(env):
    from . import mdp
    from .scenario_runtime import contact_count

    gyro = mdp.imu_gyro(env)
    accel = mdp.imu_accel(env)
    if not hasattr(env, "velocity_sensors"):
        env.velocity_sensors = Sensors(gyro)
    if not hasattr(env, "jump"):
        return gyro.new_zeros((len(gyro), 61))
    term = env.action_manager.get_term("torque")
    q = mdp.joint_positions_8d(env)
    dq = mdp.joint_velocities_8d(env)
    if env.cfg.observations["actor"].enable_corruption:
        gyro = gyro + torch.empty_like(gyro).uniform_(-0.03, 0.03)
        accel = accel + torch.empty_like(accel).uniform_(-0.15, 0.15)
        q = q + torch.empty_like(q).uniform_(-0.006, 0.006)
        dq = dq + torch.empty_like(dq).uniform_(-0.08, 0.08)
    contacts = torch.stack(
        [
            contact_count(env, (side + "_wheel_geom",), ("floor",)) > 0
            for side in ("left", "right")
        ],
        1,
    )
    if not hasattr(term, "current_scale"):
        profile = term.cfg.mit_mode
        # Torque before gearbox friction divided by effective Kt and rated current.
        term.current_scale = q.new_tensor(
            [
                profile[name]["kt_nm_a"] * profile["current_limit_a"]
                for name in ("hip", "knee", "wheel", "roll", "hip", "knee", "wheel")
            ]
        )
    current = torch.nn.functional.pad(
        (term._applied_torque / term.current_scale).clamp(-1, 1), (0, 1)
    )
    return sensor_vector(
        env.velocity_sensors,
        gyro,
        accel,
        q,
        dq,
        mdp.active_joint_mask(env),
        current,
        term.raw_action,
        contacts,
        env.jump.xyz[:, 2],
        env.episode_length_buf,
        env.step_dt,
        env.jump.cfg["link_m"],
    )


def sensor_vector(
    sensors,
    gyro,
    accel,
    q,
    dq,
    mask,
    current,
    previous,
    contacts,
    z,
    step,
    dt=0.02,
    link=0.14,
):
    """Build 61 physical columns for both MJLab and an external sensor reader."""
    lengths = 2 * link * torch.cos(math.radians(50) - q[:, 1::4] * 0.5)
    features = sensors.update(gyro, accel, contacts, lengths, z, step, dt)
    wheel = RADIUS * dq[:, 2::4].mean(1, keepdim=True)
    return torch.cat(
        (
            gyro,
            accel,
            features[:, :3],
            q,
            dq,
            mask,
            current,
            wheel,
            previous,
            features[:, 3:],
            contacts.float(),
            lengths,
        ),
        1,
    )


def body_velocity(data):
    # MJLab already applies quat_apply_inverse(root_link_quat_w, root_link_lin_vel_w).
    return data.root_link_lin_vel_b.detach().float().clone()


def migrate(state, actor):
    """Allow only the documented 65-input legacy -> 64-input physical transfer."""
    result = dict(state)
    old = state["embedding.0.weight"]
    if old.shape != (128, 65) or state["mlp.0.weight"].shape != (128, 128):
        raise ValueError("Unexpected legacy Transformer layout")
    new = torch.cat((old[:, :59], old[:, 60:]), 1)
    # Legacy phase starts at column 50; COM Vz was column 59.
    new[:, 6:9] = 0
    new[:, 33:41] = 0
    new[:, 50:59] = 0
    result["embedding.0.weight"] = new
    expected = actor.state_dict()
    if expected["mlp.0.weight"].size(1) == 131:
        result["mlp.0.weight"] = torch.nn.functional.pad(state["mlp.0.weight"], (0, 3))
    for k, v in expected.items():
        if k.startswith("velocity_head."):
            if k in result:
                raise ValueError("Unexpected existing velocity head")
            result[k] = v.clone()
    return result


def velocity_loss(pred, target, scale):
    return ((pred.float() - target.detach().float()) / scale).square().mean()


class Rollout:
    def __init__(self, algo, env, cfg):
        self.env = env
        self.cfg = cfg
        self.enabled = cfg["enabled"]
        shape = algo.storage.actions.shape[:2]
        new = algo.storage.actions.new_zeros
        self.scale = new(3).fill_(1)
        self.mean = new(3, dtype=torch.float64)
        self.m2 = self.mean.clone()
        self.count = 0
        self.summary = new((shape[0], 10))
        if self.enabled:
            self.target = new((*shape, 3))
            self.pred = new((*shape, 3))
            env.velocity_pair = new((shape[1], 6))

    def state(self):
        return dict(mean=self.mean, m2=self.m2, count=self.count, scale=self.scale)

    def restore(self, state):
        for k in ("mean", "m2", "scale"):
            getattr(self, k).copy_(state[k])
        self.count = int(state["count"])

    @torch.no_grad()
    def before(self, t):
        env = self.env
        d = env.scene["robot"].data
        if self.enabled:
            self.target[t].copy_(body_velocity(d))
        v = d.root_link_lin_vel_w[:, :2]
        tilt = torch.rad2deg((-d.projected_gravity_b[:, 2]).clamp(-1, 1).acos())
        xy = env.jump.xyz[:, :2]
        yaw = d.heading_w
        c, s = yaw.cos(), yaw.sin()
        x, y = v.unbind(-1)
        err = (torch.stack((c * x + s * y, c * y - s * x), 1) - xy).norm(dim=1)
        stationary = xy.norm(dim=1) < 1e-5
        self.pending = (
            tilt,
            v.norm(dim=1),
            err,
            stationary,
            env.episode_length_buf.clone() + 1,
        )

    @torch.no_grad()
    def prediction(self, t, actor):
        if self.enabled:
            self.pred[t].copy_(actor.velocity_prediction)
            self.env.velocity_pair.copy_(torch.cat((self.pred[t], self.target[t]), 1))

    @torch.no_grad()
    def after(self, t, valid, dones, extras):
        tilt, speed, err, still, age = self.pending
        done = dones.reshape(-1).bool() & valid
        timeout = extras.get("time_outs", torch.zeros_like(done)).reshape(-1).bool()
        fall = getattr(self.env.jump, "fall", done & ~timeout) & valid
        stationary = still & valid
        moving = ~still & valid

        def total(x, m):
            return torch.where(m, x, 0.0).sum()

        self.summary[t].copy_(
            torch.stack(
                (
                    valid.sum(),
                    total(tilt, valid),
                    total(speed, stationary),
                    stationary.sum(),
                    total(err, moving),
                    moving.sum(),
                    fall.sum(),
                    total(age, done),
                    done.sum(),
                    timeout.sum(),
                )
            )
        )

    @torch.no_grad()
    def prepare(self, valid):
        n, tilt, drift, still, tracking, moving, falls, age, ends, _ = self.summary.sum(
            0
        ).tolist()
        dt = self.env.step_dt
        metrics = dict(
            balance_duration_s=age * dt / max(ends, 1),
            falls_per_minute=60 * falls / max(n * dt, 1e-6),
            zero_command_drift_m_s=drift / max(still, 1),
            tracking_mae_m_s=tracking / max(moving, 1),
            tilt_deg=tilt / max(n, 1),
        )
        if self.enabled:
            mask = (
                valid[..., 0]
                & torch.isfinite(self.target).all(-1)
                & torch.isfinite(self.pred).all(-1)
            )
            truth = self.target[mask]
            pred = self.pred[mask]
            if truth.numel():
                if self.cfg["normalize_targets"]:
                    # Normalize residuals with cumulative per-axis standard deviation.
                    # Predictions and their actor inputs always stay in m/s.
                    variance, mean = torch.var_mean(truth, dim=0, correction=0)
                    size = len(truth)
                    delta = mean.double() - self.mean
                    ratio = size / (self.count + size)
                    self.m2.add_(
                        variance.double() * size + delta.square() * self.count * ratio
                    )
                    self.mean.add_(delta * ratio)
                    self.count += size
                    self.scale.copy_((self.m2 / self.count).sqrt().clamp_min(0.1))
                error = pred - truth
                metrics["velocity_rmse"] = error.square().mean().sqrt().item()
                metrics["velocity_loss"] = velocity_loss(pred, truth, self.scale).item()
                for key, x in (
                    ("mae", error.abs()),
                    ("predicted", pred),
                    ("ground_truth", truth),
                    ("bias", error),
                ):
                    metrics.update(
                        {
                            "velocity_" + key + "_" + axis: value
                            for axis, value in zip("xyz", x.mean(0).tolist())
                        }
                    )
        return metrics if self.cfg["log_metrics"] else {}
