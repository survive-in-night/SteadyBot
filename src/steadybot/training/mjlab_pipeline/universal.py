"""Universal C curriculum and hardware observation boundary."""

import math
import torch
from .jump_residual import AssistedSkills
from .velocity import body_velocity
from . import mdp


def cosine_lr(initial, cfg, iteration):
    """Use the absolute PPO iteration so checkpoint resumes retain the phase."""
    start = cfg.get("lr_start_step", 0)
    end = start + cfg["lr_steps"] - 1
    decay = cfg.get("lr_decay_start", start)
    if not start <= decay <= end:
        raise ValueError("LR decay must start within the stage")
    if "mopd" in cfg:
        warmup = cfg["mopd"]["warmup"]
        decay = start + warmup - 1
        if iteration <= decay:
            return initial * (.1 + .9 * max(0, iteration - start) / max(1, warmup - 1))
    local = iteration - decay
    last = max(1, end - decay)
    if local <= 0:
        return initial
    floor = cfg["lr_floor"]
    if local >= last:
        return floor
    return floor + (initial - floor) * .5 * (1 + math.cos(math.pi * local / last))


class Curriculum(AssistedSkills):
    def __init__(self, weights, focus=None, course=None):
        super().__init__(weights)
        self.windows = 0
        self.focus = focus
        self.updates = 0 if self.focus else -1
        self.recovery = False
        self.stand_eval = -1.0
        self.retention = [None, None]
        self.reach_floor = (course or {}).get("min_level", 1) - 1
        self.reach_level = self.reach_floor
        self.reach_streak = 0
        self.reach_mastery = 0.0
        self.reach_rate = -1.0

    def observe(self, hits, trials):
        super().observe(hits, trials)
        if self.focus == "jump_mix":
            # 480-step windows. Skip sparse samples and avoid reacting to one reset burst.
            for k, i in enumerate((0, 8)):
                if trials[i] >= 128:
                    rate = hits[i] / trials[i]
                    old = self.retention[k]
                    self.retention[k] = rate if old is None else .8 * old + .2 * rate

    def observe_reach(self, course, trials, wins, advanced):
        if trials < course["min_trials"]:
            return False
        self.reach_rate = wins / trials
        # Partial progress supplies a speed signal before the first full holds.
        self.reach_mastery = 0.75 * self.reach_mastery + 0.25 * advanced / trials
        self.reach_streak = self.reach_streak + 1 if self.reach_rate >= course["success_rate"] else 0
        if self.reach_streak >= course["windows"] and self.reach_level + 1 < len(course["levels"]):
            self.reach_level += 1
            self.reach_streak = 0
            self.reach_rate = -1.0
        return True

    # Noisy rollout scores remain in rates for monitoring only.
    def observe_stand(self, passed, trials):
        if trials != 128 or not 0 <= passed <= trials:
            raise ValueError("Expected 128 complete policy-only stand trials")
        self.stand_eval = passed / trials
        self.windows = min(3, self.windows + 1) if self.stand_eval >= 0.85 else 0
        if self.updates < 0 and self.windows == 3:
            self.updates = 0
        self.recovery = self.stand_eval < 0.70

    def probe_due(self, steps):
        # Five rollouts per gate window. After unlock only monitor regression.
        return not self.focus and steps > 0 and steps % (480 if self.updates < 0 else 2400) == 0

    def mix(self):
        if self.focus:
            # Skip both the stand gate and the ramp, without fast-forwarding
            # the independent 2,000-update imitation decay.
            weights = list(self.weights)
            if self.focus == "jump_mix":
                # Only rebalance the unreserved pool. At most 25% of any donor.
                donors = (1, 2, 3, 6, 8)
                budget = sum(weights[i] for i in donors)
                boosts = [0. if rate is None else min(1., max(0., (goal - rate) / .3))
                          for rate, goal in zip(self.retention, (.65, .55))]
                share = .125 * sum(boosts)
                for i in donors:
                    weights[i] *= 1 - share
                for i, boost in zip((0, 7), boosts):
                    weights[i] += budget * .125 * boost
            return weights
        factor = min(1.0, max(0, self.updates) / 200)
        if self.recovery:
            factor *= 70 / 85
        rest = [v * factor for v in self.weights[1:]]
        return [100 - sum(rest), *rest]

    def restore(self, state, heights_changed):
        super().restore(state, heights_changed)
        if self.focus == "jump_mix" and state.get("focus") == self.focus:
            self.retention = list(state.get("retention", [None, None]))
        self.updates = state["updates"]
        if self.focus:
            self.updates = max(0, self.updates)
            # Reach-only training must not exhaust the jump assistance budget.
            if self.focus == "jump_mix" and state.get("focus") != self.focus:
                self.updates = 0
            if self.focus in ("reach_flat", "reach_terrain") and state.get("focus") == self.focus:
                for key in ("reach_level", "reach_streak", "reach_mastery", "reach_rate"):
                    if key in state:
                        setattr(self, key, state[key])
                # The active scenario sets the floor even when resuming an easier level.
                if self.reach_level < self.reach_floor:
                    self.reach_level = self.reach_floor
                    self.reach_streak = 0
                    self.reach_rate = -1.0
                    self.extra[1] = -1.0
            self.windows, self.stand_eval, self.recovery = 0, -1.0, False
            return
        # Never combine legacy exploratory windows with deterministic checks.
        self.stand_eval = state.get("stand_eval", -1.0)
        self.windows = state["windows"] if self.stand_eval >= 0 else 0
        self.recovery = self.stand_eval >= 0 and self.stand_eval < 0.70


def calibrate_roll(position, at_stop, stop_angle):
    return position - at_stop + stop_angle


def pack(imus, q, dq, previous, radar):
    motors = torch.stack((q, dq, previous), -1)
    return torch.cat(
        [
            imus[:, 0],
            *(
                torch.cat((imus[:, i + 1], motors[:, k]), 1)
                for i, k in enumerate((0, 4, 1, 5))
            ),
            motors[:, 2::4].flatten(1),
            motors[:, 3::4].flatten(1),
            radar,
        ],
        1,
    )


class Instruments:
    def __init__(self, env, c):
        self.c = c
        n = env.num_envs
        self.index = torch.tensor(
            [
                int(env.sim.mj_model.sensor(f"robot/{side}_{link}_{tag}").adr[0]) + i
                for link in ("upper", "lower")
                for side in ("left", "right")
                for tag in ("accelerometer", "gyro")
                for i in range(3)
            ],
            device=env.device,
        )
        zero = torch.zeros(n, 5, 6, device=env.device)
        self.bias = zero.clone()
        self.mount = zero[:, :, :3].clone()
        self.noise = zero.new_tensor([c["accel_noise"]] * 3 + [c["gyro_noise"]] * 3)
        self.off = zero.new_zeros(n, dtype=torch.bool)
        self.radar = zero.new_zeros(n, 3)
        self.queue = [zero.new_zeros(n, 49) for _ in range(c["delay_steps"] + 1)]
        self.tick = torch.zeros(n, device=env.device, dtype=torch.long)
        self.last = zero.new_full((n,), -1, dtype=torch.long)

    def read(self, env):
        c = self.c
        uniform, normal = torch.rand_like, torch.randn_like
        if getattr(env, "paired_trials", 0):
            # Repeat innovations, not readings. Each controller still sees its own physics.
            n = env.paired_trials
            def paired(draw, x):
                return draw(x[:n]).repeat(env.num_envs // n, *([1] * (x.ndim - 1)))
            uniform = lambda x: paired(torch.rand_like, x)
            normal = lambda x: paired(torch.randn_like, x)
        j = env.jump
        raw = torch.cat(
            (
                mdp.imu_accel(env),
                mdp.imu_gyro(env),
                env.sim.data.sensordata.index_select(1, self.index),
            ),
            1,
        ).view(-1, 5, 6)
        reset = self.last != env.steadybot_episode_counters
        self.tick = torch.where(reset, 0, self.tick + 1)
        self.last.copy_(env.steadybot_episode_counters)
        self.off = torch.where(reset, uniform(j.age) < c["radar_off"], self.off)
        self.bias = torch.where(
            reset[:, None, None],
            normal(raw) * c["bias"],
            self.bias + normal(raw) * c["drift"],
        )
        self.mount = torch.where(
            reset[:, None, None],
            normal(self.mount) * c["mount_rad"],
            self.mount,
        )
        imu = raw + torch.linalg.cross(
            self.mount.repeat(1, 1, 2).reshape(-1, 3), raw.reshape(-1, 3)
        ).view_as(raw)
        imu = imu + (self.bias + normal(raw)) * self.noise
        q = env.scene["robot"].data.joint_pos[
            :, env.action_manager.get_term("torque")._target_ids
        ]
        q = torch.atan2(q.sin(), q.cos())
        # The simulated endstop is ideal. On hardware pass the measured pair
        # of encoder angles latched during the lower-stop homing cycle.
        stop = -torch.pi / 18
        q[:, 3::4] = calibrate_roll(
            q[:, 3::4], getattr(env, "roll_encoder_at_stop", stop), stop
        )
        quantum = c["encoder_quantum"]
        q = (q / quantum).round() * quantum
        dq = mdp.joint_velocities_8d(env)
        dq = dq + normal(dq) * c["velocity_noise"]
        data = env.scene["robot"].data
        confidence = ((-data.projected_gravity_b[:, 2] - 0.7) / 0.3).clamp(0, 1)
        # No controller phase signal. Simulate loss of ground return with range and inclination.
        clearance = torch.where(reset, 0.2, getattr(j, "actual", j.age * 0 + 0.2))
        confidence = confidence * ((0.43 - clearance) / 0.18).clamp(0, 1)
        valid = (
            ~self.off & (uniform(j.age) > c["radar_drop"]) & (confidence > 0)
        )
        xy = body_velocity(data)[:, :2] + normal(q[:, :2]) * (
            c["radar_noise"] + 1 - confidence[:, None]
        )
        radar = torch.cat((xy, confidence[:, None]), 1) * valid[:, None]
        self.radar = torch.where(
            (reset | (self.tick % c["radar_period"] == 0))[:, None], radar, self.radar
        )
        new = torch.cat((imu.flatten(1), q, dq, self.radar), 1)
        # A radar packet is atomic. Never mix a stale component and new confidence.
        lost = uniform(new[:, :46]) < c["drop"]
        new[:, :46] = torch.where(
            lost & ~reset[:, None], self.queue[-1][:, :46], new[:, :46]
        )
        self.queue = self.queue[1:] + [new]
        for old in self.queue[:-1]:
            old.copy_(torch.where(reset[:, None], new, old))
        imu, q, dq, radar = self.queue[0].split((30, 8, 8, 3), 1)
        return pack(
            imu.view(-1, 5, 6),
            q,
            dq,
            env.action_manager.get_term("torque").raw_action,
            radar,
        )


def sensors(env):
    if not hasattr(env, "jump"):
        return torch.zeros(env.num_envs, 57, device=env.device)
    if not hasattr(env, "instruments"):
        env.instruments = Instruments(env, env.jump.cfg["universal"]["sensors"])
    env.hardware = env.instruments.read(env)
    return env.hardware


def ground(env, xy):
    if hasattr(getattr(env, "jump", None), "ditch"):
        # Reference clearance to bank height throughout flight across the gap.
        from .ditch import DECK
        course = env.jump.ditch
        mask = course.active.view(-1, *([1] * (xy.ndim - 2)))
        deck = DECK
        if getattr(course, "step_id", None) is not None:
            x = xy[..., 0] - env.scene.env_origins[:, 0].view_as(mask)
            h = course.step_height.view_as(mask)
            deck = DECK + h * (x >= 0) + h * (x >= course.tread)
        return torch.where(mask, deck, _ground(env, xy))
    return _ground(env, xy)


def _ground(env, xy):
    from .terrain import HALF, N, STEP

    if not hasattr(env, "ground_grid"):
        m = env.sim.mj_model
        env.ground_grid = torch.tensor(
            m.hfield_data.reshape(-1) * m.hfield_size[0, 2],
            dtype=torch.float32,
            device=env.device,
        )
    origins = env.scene.env_origins
    if (xy.is_cuda and xy.dtype == torch.float32 and not xy.requires_grad
            and xy.numel() and xy.shape[0] == len(origins) and xy.shape[-1] == 2
            and origins.dtype == torch.float32 and env.ground_grid.numel() == N * N):
        from .ground_kernel import sample
        return sample(env.ground_grid, xy, origins)
    uv = (
        (xy - env.scene.env_origins[:, :2].view(-1, *([1] * (xy.ndim - 2)), 2)) + HALF
    ) / STEP
    ij = uv.long().clamp(0, N - 2)
    a, b = (uv - ij).clamp(0, 1).unbind(-1)
    i = ij[..., 1] * N + ij[..., 0]
    h = env.ground_grid
    return (
        h[i] * (1 - torch.maximum(a, b))
        + h[i + N + 1] * torch.minimum(a, b)
        + h[i + 1] * (a - b).relu()
        + h[i + N] * (b - a).relu()
    )


def slope_cosine(env, center, offsets, heights=None):
    """Estimate steepness from the wheel footprint, independent of body yaw."""
    if heights is None:
        heights = ground(env, center[:, None, :] + offsets)
    gradient = (heights[:, :2] - heights[:, 2:]) / (2 * offsets[0, 0])
    return torch.rsqrt(1 + gradient.square().sum(1))


def slope_level_cost(tilt_cos, slope_cos, enabled, cfg):
    """Gravity defines level. Terrain steepness only scales the penalty."""
    full = 1 - math.cos(math.radians(cfg["full_slope_deg"]))
    strength = ((1 - slope_cos) / full).clamp(0, 1)
    limit = math.cos(math.radians(cfg["deadband_deg"]))
    cost = 2 * cfg["weight"] * (limit - tilt_cos).relu()
    return cost.clamp_max(cfg["cap"]) * strength * enabled


@torch.inference_mode()
def evaluate_stand(wrapper, policy, env):
    """Flat, seeded five-second trials with the actual inference controller."""
    j = env.jump
    j.skills.updates = -1
    j.guide.off = True
    j.guide.fade = 0.0
    j.evaluation = True
    wrapper.seed(742)
    env.steadybot_episode_counters.zero_()
    env.instruments.last.fill_(-1)
    obs, _ = wrapper.reset()
    policy.reset()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(round(5 / env.step_dt)):
        obs, _, done, _ = wrapper.step(policy(obs))
        policy.reset(done.bool())
        alive &= ~done.flatten().bool()
    return dict(passed=int((alive & j.stand_pass).sum()), trials=env.num_envs,
                survived=int(alive.sum()), seed=742)


def evaluation_updates(checkpoint, updates):
    if updates is not None:
        return int(updates)
    if checkpoint.name == "initial.pt":
        return 0
    if checkpoint.stem.startswith("model_") and checkpoint.stem[6:].isdigit():
        return int(checkpoint.stem[6:]) + 1
    return int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iter"]) + 1


@torch.inference_mode()
def evaluate(wrapper, policy, env, checkpoint, updates, *, recorder=None, seed=742, output=None):
    """First trial only. Keep all nine cohorts in one GPU batch."""
    import json

    j = env.jump
    # Actor-only loading does not restore the simulator's spawn schedule.
    updates = evaluation_updates(checkpoint, updates)
    env.ppo_updates = updates
    j.skills.updates = 2000
    j.guide.off = True
    j.guide.fade = 0.0
    j.evaluation = True
    wrapper.seed(seed)
    env.steadybot_episode_counters.zero_()
    obs, _ = wrapper.reset()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    policy.reset(alive.clone())
    skill = j.task.clone()
    held, drive, jumped, landed, won, brake, turn = [
        torch.zeros_like(alive) for _ in range(7)
    ]
    time, error, drift, peak, tilt = torch.zeros(5, env.num_envs, device=env.device)
    for t in range(2252):
        action = policy(obs)
        if recorder is not None:
            recorder.record(obs, action, j.phase, alive)
        obs, _, done, _ = wrapper.step(action)
        ended = done.flatten().bool()
        policy.reset(ended)
        won |= alive & j.mix.last_success
        alive &= ~ended
        time += alive
        error += (j.actual - j.height).abs() * alive
        drift += j.xy_speed * alive
        tilt += j.tilt_cosine.clamp(-1, 1).acos() * alive
        peak = torch.maximum(peak, j.peak * alive)
        held |= alive & (j.held >= 0.999)
        drive |= alive & (j.mix.speed_hold >= 0.999)
        jumped |= alive & (j.flight > 0)
        landed |= alive & (j.landings > 0)
        brake |= alive & j.mix.brake & (j.held >= 0.999)
        turn |= alive & ~j.mix.brake & (j.slot_age >= 6) & (j.mix.speed_hold >= 0.999)
        if t == 249:
            won |= alive & (j.stand_pass | (((skill == 1) | (skill == 2)) & held)
                            | ((skill == 3) & drive))
            alive &= skill >= 4
        if t == 499:
            won |= alive & (
                ((skill < 6) & jumped & landed) | ((skill == 6) & brake & turn)
            )
            alive &= skill >= 7
        if t % 100 == 0 and not alive.any().item():
            break
    names = "stand crouch extend drive jump moving_jump maneuver reach follow".split()
    metrics = dict(
        success=won,
        seconds=time * env.step_dt,
        height_mae_m=error / time.clamp_min(1),
        speed_m_s=drift / time.clamp_min(1),
        tilt_rad=tilt / time.clamp_min(1),
        peak_m=peak,
        takeoff=jumped,
        landing=landed,
    )
    report = {
        k: dict(zip(names, v.float().reshape(9, 128).mean(1).tolist()))
        for k, v in metrics.items()
    }
    if recorder is not None:
        recorder.save(skill, won)
    out = output or checkpoint.parent / "evaluations"
    out.mkdir(exist_ok=True)
    course = j.cfg["universal"].get("reach_course", {})
    report["evaluation"] = dict(seed=seed, updates=updates, trials_per_task=128,
                                front_only=updates < course.get("front_only_updates", 0))
    (out / f"universal_{updates}.json").write_text(json.dumps(report, indent=2))
    print(report)
    return report
