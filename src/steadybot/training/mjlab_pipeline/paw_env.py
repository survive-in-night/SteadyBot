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
from .paw_model import SIDES, TOES, make_spec
from .universal_model import pack_body_imu


PROFILE = ROOT / "modes/universal_c/paws_training.json"


def profile():
    return json.loads(PROFILE.read_text(encoding="utf-8"))


def curriculum(cfg, iteration):
    """The first walking update uses the configured initial speed."""
    if iteration <= cfg["stand_iterations"]:
        return "Stand", 0.0
    start = cfg["stand_iterations"] + 1
    t = min(1.0, (iteration - start) / max(1, cfg["full_speed_iteration"] - start))
    return "Walk", cfg["start_speed_m_s"] + (cfg["max_speed_m_s"] - cfg["start_speed_m_s"]) * t


class NativeSim:
    """Small CPU reference runs using the native solver and identical controls."""

    def __init__(self, model, n):
        self.model = model
        self.worlds = [mj.MjData(model) for _ in range(n)]
        self.data = SimpleNamespace(**{
            name: torch.zeros(n, *getattr(self.worlds[0], name).shape)
            for name in ("qpos", "qvel", "ctrl", "sensordata", "geom_xpos")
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
            for name in ("qpos", "qvel", "sensordata", "geom_xpos"):
                getattr(self.data, name)[i].copy_(torch.from_numpy(getattr(world, name)))

    def step(self):
        self._run(mj.mj_step)

    def forward(self):
        self._run(mj.mj_forward)


class PawEnv:
    def __init__(self, cfg, device, iteration=1):
        self.cfg, self.device = cfg, device
        self.num_envs = n = cfg["num_envs"]
        physics = cfg["physics"]
        self.substeps = physics["decimation"]
        self.dt = physics["timestep"]
        self.step_dt = self.dt * self.substeps
        self.episode_steps = round(cfg["curriculum"]["episode_seconds"] / self.step_dt)
        self.model = m = make_spec().compile()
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
        self.radius = float(m.geom_size[pads[0], 0])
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
        self.delay = [zeros(6) for _ in range(self.act["delay_steps"])]
        self.age = zeros().long()
        self.command = zeros(3)
        self.command[:, 2] = LEGS["heights_m"][1]
        self.walk_draw, self.radar_draw, self.score, self.reward = (zeros() for _ in range(4))
        self.body_velocity, self.last_xy = zeros(3), zeros(6, 2)
        self.swing_time = zeros(2)
        self.last_landing = zeros().long()
        self.contacts = zeros(6).bool()
        self.env_ids = torch.arange(n, device=device)
        self._reset(self.env_ids)
        self.sim.forward()
        self._state()
        self.last_xy.copy_(self.positions[:, :, :2])
        self.set_iteration(iteration)

    def set_iteration(self, iteration):
        self.stage, self.speed_cap = curriculum(self.cfg["curriculum"], iteration)

    def _reset(self, ids):
        self.sim.reset(ids)
        count = len(ids)
        self.qvel[ids, :2] = self.cfg["control"]["start_velocity_m_s"] * torch.randn(count, 2, device=self.device)
        self.qvel[ids, 3:6] = self.cfg["control"]["start_angular_velocity_rad_s"] * torch.randn(count, 3, device=self.device)
        self.gains[ids] = 1 + self.gain_var * (2 * torch.rand(count, 6, device=self.device) - 1)
        self.bias[ids] = self.bias_std * torch.randn(count, 6, device=self.device)
        self.walk_draw[ids], self.radar_draw[ids] = torch.rand(2, count, device=self.device)
        self.command[ids, :2] = 0
        for field in (self.age, self.score, self.reward, self.previous, self.older, self.swing_time,
                      self.applied_action, self.last_landing, *self.delay):
            field[ids] = 0

    def _state(self):
        self.R = matrix_from_quat(self.qpos[:, 3:7])
        self.body_velocity.copy_(torch.bmm(self.qvel[:, None, :3], self.R).squeeze(1))
        # A forward command follows yaw. Project onto the flat floor so
        # pitching during a step cannot turn vertical motion into progress.
        heading = torch.nn.functional.normalize(self.R[:, :2, 0], dim=1)
        vx, vy = self.qvel[:, 0], self.qvel[:, 1]
        self.horizontal = torch.stack((heading[:, 0] * vx + heading[:, 1] * vy,
                                       heading[:, 0] * vy - heading[:, 1] * vx), 1)
        self.positions = self.data.geom_xpos[:, self.pads]
        # Sphere/plane contact on the level training floor. Do not feed contact to the actor.
        self.clearance = self.positions[:, :, 2] - self.radius
        self.contacts.copy_(self.clearance <= 0.0001)
        self.support = self.contacts.view(-1, 2, 3).any(-1)

    def observations(self):
        sensor = self.cfg["sensors"]
        imu = self.data.sensordata[:, self.imu] + self.bias + self.imu_std * torch.randn_like(self.bias)
        q = self.qpos[:, self.q_ids] + sensor["encoder_angle_noise"] * torch.randn_like(self.previous)
        dq = self.qvel[:, self.v_ids] + sensor["encoder_speed_noise"] * torch.randn_like(self.previous)
        on = ((self.radar_draw >= sensor["radar_off_episodes"]) &
              (torch.rand_like(self.radar_draw) >= sensor["radar_dropout"])).float().unsqueeze(1)
        velocity = self.body_velocity[:, :2] + sensor["radar_noise"] * torch.randn_like(q[:, :2])
        radar = torch.cat((velocity * on, on), 1)
        actor = pack_body_imu(imu, q, dq, self.previous, radar, self.command)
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
        v = self.horizontal
        track = ((v - self.command[:, :2]) / (0.12 + forward[:, None] * .35)).square().sum(1)
        stand = torch.exp(-self.qpos[:, :2].square().sum(1) / .04)
        both = self.support.all(1)
        one = self.support[:, 0] ^ self.support[:, 1]
        slip = (self.positions[:, :, :2] - self.last_xy).norm(dim=2) / self.step_dt
        slip = (slip.clamp(max=1) * self.contacts).mean(1)
        clearance = self.clearance.view(-1, 2, 3).amin(2).amax(1)
        # A step must change the supporting leg. Bouncing on both feet or
        # repeatedly tapping the same paw cannot collect this bonus.
        landed = self.support & (self.swing_time > .08)
        side = landed[:, 0].long() - landed[:, 1].long()
        landing = (side != 0) & (side != self.last_landing)
        self.last_landing.copy_(torch.where(landing, side, self.last_landing))
        self.swing_time.copy_(torch.where(self.support, 0., self.swing_time + self.step_dt))
        progress = (v[:, 0] / forward.clamp(min=.1)).clamp(0, 1)
        reach = (clearance / .025).clamp(0, 1) * one * progress
        jerk = (action - 2 * self.previous + self.older).square().sum(1)
        reward = (
            c["upright"] * torch.exp(-16 * (1 - upright))
            + c["height"] * torch.exp(-((height - self.command[:, 2]) / .035).square())
            + c["velocity"] * torch.exp(-track)
            + c["yaw_rate"] * torch.exp(-self.qvel[:, 5].square() * 4)
            + c["support"] * torch.where(walking, self.support.any(1), both).float()
            + torch.where(walking, c["swing_clearance"] * reach, c["drift"] * stand)
            - c["slip"] * slip
            - c["effort"] * (self.ctrl / self.limit).square().sum(1)
            - c["action_change"] * (action - self.previous).square().sum(1)
            - c["oscillation"] * jerk * (self.age >= 3)
        ) * self.step_dt + c["step"] * landing * walking * progress
        low = self.data.geom_xpos[:, self.base, 2] - (self.R[:, 2].abs() * self.half_box).sum(1)
        invalid = ~(torch.isfinite(self.qpos).all(1) & torch.isfinite(self.qvel).all(1) & torch.isfinite(reward))
        fall = (low <= 0) | (upright < .64) | (height < .125) | invalid
        self.reward.copy_(torch.where(fall, -c["fall"], reward))
        self.score.add_(self.reward)
        return fall, invalid

    def step(self, raw):
        action = raw.tanh()
        self.delay.append(action)
        drive = self.delay.pop(0)
        drive = torch.where(drive.abs() >= self.act["dead_zone"], drive, 0.)
        self.applied_action.copy_(drive)
        target = (self.neutral + self.range * drive).clamp(self.lower, self.upper)
        for _ in range(self.substeps):
            self._drive(target)
        self.sim.forward()
        self._state()
        self.age.add_(1)
        fall, invalid = self._outcome(action)
        timeout = (self.age >= self.episode_steps) & ~fall
        done = fall | timeout
        # Capture physical outcomes before individual worlds are reset.
        stats = torch.stack((self.reward.sum(), done.sum(), timeout.sum(), self.support.all(1).sum(),
                             self.horizontal[:, 0].nan_to_num().sum(), self.command[:, 0].sum(),
                             self.qpos[:, 2].nan_to_num().sum()))
        self.older.copy_(self.previous)
        self.previous.copy_(action)
        self.bias.add_(torch.randn_like(self.bias), alpha=self.cfg["sensors"]["imu_drift_per_sqrt_s"] * math.sqrt(self.step_dt))
        rewards = self.reward.clone()
        ids = done.nonzero(as_tuple=True)[0]
        if len(ids):
            self._reset(ids)
            self.sim.forward()
            self._state()
        self.last_xy.copy_(self.positions[:, :, :2])
        cfg = self.cfg["curriculum"]
        ratio = (self.walk_draw - cfg["stand_fraction"]) / (1 - cfg["stand_fraction"])
        target_speed = self.speed_cap * (.5 + .5 * ratio) * (ratio >= 0)
        self.command[:, 0] = torch.minimum(target_speed, self.age * self.step_dt * cfg["acceleration_m_s2"])
        return self.observations(), rewards, done, {
            "time_outs": timeout, "invalid_physics": invalid, "paw_stats": stats,
        }
