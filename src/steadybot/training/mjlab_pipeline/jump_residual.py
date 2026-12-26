"""Jump and stationary posture assistance. PPO samples and replays the original Gaussian actions."""

from .hardware import HEIGHT_OFFSET
import math
import torch

from .jump_mix import MixedSkills

ASSIST = ((1.0, 0.15), (0.75, 0.35), (0.5, 0.60), (0.25, 0.80), (0.0, 1.0))
LEG_SLOTS = (0, 1, 4, 5)


def expand_inputs(state, actor):
    """Insert zero connections before XYZ. New normalizer scales start at unity."""
    result = state.copy()
    keys = (
        ("embedding.0.weight",)
        if actor
        else (
            "mlp.0.weight",
            "obs_normalizer._mean",
            "obs_normalizer._var",
            "obs_normalizer._std",
        )
    )
    for key in keys:
        x = state[key]
        if x.shape[-1] != (53 if actor else 95):
            raise ValueError(f"Unexpected Jump input shape at {key}")
        fill = float(key.endswith(("_var", "_std")))
        result[key] = torch.cat(
            (x[..., :-3], x.new_full((*x.shape[:-1], 12), fill), x[..., -3:]), -1
        )
    return result


class AssistedSkills(MixedSkills):
    def __init__(self, weights):
        super().__init__(weights)
        self.bad = self.release = 0
        self.jump_rates = [-1.0] * 3
        self.pose_levels = [1, 1]
        self.pose_streak = [0, 0]
        self.pose_rates = [-1.0] * 4

    def mix(self):
        weights = list(self.weights)
        if self.level >= 2:
            weights[4] -= 10
            weights[5] += 10
        # Redistribute five percentage points per successful unassisted window.
        for i in range(self.release):
            weights[4] -= 5
            weights[i] += 5
        return weights

    def restore(self, state, heights_changed):
        super().restore(state, heights_changed)
        for key in ("bad", "release", "jump_rates", "extra"):
            setattr(self, key, state[key])

        if not heights_changed:
            for key in ("pose_levels", "pose_streak", "pose_rates"):
                if key in state:
                    setattr(self, key, list(state[key]))

    def observe_poses(self, hits, trials):
        # Scheduled crouch/extension, then their independent policy-only probes.
        self.pose_rates = [h / n if n else -1.0 for h, n in zip(hits, trials)]
        for i, level in enumerate(self.pose_levels):
            n = trials[i]
            score = self.pose_rates[i]
            if level == 5:
                n += trials[i + 2]
                score = (hits[i] + hits[i + 2]) / max(1, n)
            passed = score >= 0.8 and (
                level < 4 or (trials[i + 2] >= 16 and self.pose_rates[i + 2] >= 0.8)
            )
            direction = (int(passed) - int(score < 0.45)) if n >= 128 else 0
            prev = self.pose_streak[i]
            streak = prev + direction if prev * direction > 0 else direction
            if abs(streak) >= 2:
                self.pose_levels[i] = min(5, max(1, level + direction))
                streak = 0
            self.pose_streak[i] = streak

    def observe(self, hits, trials):
        if len(trials) == 15:
            self.observe_poses(hits[11:], trials[11:])
        for rates, offset in ((self.rates, 0), (self.extra, 7)):
            for i in range(len(rates)):
                if trials[offset + i]:
                    rates[i] = hits[offset + i] / trials[offset + i]
        n = trials[10]
        if n < 128:
            self.streak = self.bad = 0
            return
        self.jump_rates = [hits[i] / n for i in (10, 5, 6)]
        lift, land, _ = self.jump_rates
        ok = lift >= 0.75 and land >= 0.60
        self.bad = self.bad + 1 if land < 0.35 else 0
        self.streak = self.streak + 1 if ok else 0
        if self.bad >= 2 and self.level > 1:
            self.level -= 1
            self.bad = self.release = 0
        elif self.level == 5 and ok:
            self.release = min(4, self.release + 1)
        elif self.streak >= 2 and self.level < 5:
            self.level += 1
            self.streak = 0


def features(env):
    if not hasattr(env, "jump"):
        return torch.zeros((env.num_envs, 12), device=env.device)
    j = env.jump
    # Joint geometry is defined relative to a 100-degree bend at q=0.
    term = env.action_manager.get_term("torque")
    knees = term._entity.data.joint_pos[:, term._target_ids[1::4]]
    lengths = 2 * j.cfg["link_m"] * torch.cos(math.radians(50) - knees * 0.5)
    return torch.cat(
        (
            (j.phase[:, None] == j.guide.codes).float(),
            j.guide.elapsed[:, None].clamp_max(1),
            j.support.float(),
            j.vz[:, None],
            lengths,
        ),
        1,
    )


class Posture:
    """Latch the curriculum per command. Normal stance only fades out prior aid."""

    def __init__(self, j):
        self.kind = torch.zeros_like(j.ticks)
        self.level = torch.full_like(j.ticks, 4)
        self.probe = torch.zeros_like(j.age, dtype=torch.bool)
        self.last_z = torch.full_like(j.age, 0.2)
        self.slot = torch.full_like(j.ticks, -1)
        self.previous = j.age.new_zeros((len(j.age), 4))
        self.delta = torch.zeros_like(j.age)
        self.initial = j.age.new_zeros((len(j.age), 2))
        self.blend = self.initial.clone()
        self.checks = j.age.new_zeros((len(j.age), 7))

    def reset(self, ids):
        self.kind[ids] = 0
        self.level[ids] = 4
        self.probe[ids] = False
        self.last_z[ids] = 0.2
        self.slot[ids] = -1
        self.previous[ids] = 0
        self.delta[ids] = 0
        self.initial[ids] = self.blend[ids] = 0
        self.checks[ids] = 0

    def apply(self, j, g, height, assist, scale):
        from .jump import targets

        z = j.xyz[:, 2]
        still = (j.phase == 0) & (j.xyz[:, :2].norm(dim=1) <= 1e-5) & (z <= 0.5)
        new = (self.slot != j.applied_slot) | (z != self.last_z)
        self.slot.copy_(j.applied_slot)
        self.last_z.copy_(z)
        # The random drive bearing is unused and independent for stationary poses.
        sample = j.samples[:, :, 2].gather(1, j.applied_slot[:, None]).squeeze(1)
        start = still & new & (z != 0.2)
        self.probe.copy_(
            torch.where(
                start,
                (sample < j.cfg.get("imitation", {}).get("solo", 0.1)) & (not j.manual),
                self.probe,
            )
        )
        low, high = j.skills.pose_levels
        self.level.copy_(
            torch.where(start, torch.where(z < 0.2, low - 1, high - 1), self.level)
        )
        self.kind.copy_(torch.where(start, torch.where(z < 0.2, 1, 2), self.kind))
        t = ((j.slot_age + 0.02) / 0.6).clamp_max(1)
        ramp = t.square() * (3 - 2 * t)
        self.kind.masked_fill_(~still | ((z == 0.2) & (t >= 1)), 0)
        active = self.kind != 0
        ref = torch.lerp(j.old_height, targets(z, j.cfg)[0], ramp)
        # Blend from the actual previous pair even on direct crouch -> extend.
        # Store policy attenuation so that the all-zero pair means no intervention.
        self.initial.copy_(torch.where(new[:, None], self.blend, self.initial))
        a, s = g.table[self.level].unbind(1)
        end = torch.stack((a, 1 - s), 1) * (z != 0.2)[:, None]
        self.blend.copy_(torch.lerp(self.initial, end, ramp[:, None]))
        self.blend.masked_fill_((~active | self.probe | g.off)[:, None], 0)
        return (
            torch.where(active, ref, height),
            torch.where(j.phase > 0, assist, self.blend[:, 0]),
            torch.where(j.phase > 0, scale, 1 - self.blend[:, 1]),
        )


class Guide:
    def __init__(self, j):
        self.codes = torch.arange(6, device=j.age.device)
        self.table = j.age.new_tensor(ASSIST)
        self.level = j.ticks.clone()
        self.elapsed = torch.zeros_like(j.age)
        self.reason = j.ticks.clone()
        self.lifted = j.age.bool()
        self.off = False
        self.wheels = None
        self.angles = j.xyz.new_zeros((len(j.age), 4))
        self.command = self.angles.clone()
        knee_max = j.cfg.get("universal", {}).get("knee_max_deg", 26)
        self.bounds = (
            j.age.new_tensor([[30.0, knee_max] * 2, [20.0, 62.0] * 2])
            * math.pi
            / 180
        )
        self.slots = self.codes.new_tensor(LEG_SLOTS)
        self.pose = None
        if j.cfg.get("posture_assist") and hasattr(j, "slot_age"):
            self.pose = Posture(j)
        self.strength = torch.zeros_like(j.age)
        self.fade = 1.0
        self.demo = j.age.new_zeros((len(j.age), 8)) if j.cfg.get("imitation") else None

    def reset(self, ids):
        if self.wheels is not None and self.wheels.legs is not None:
            self.wheels.legs.tilt[ids] = 0
            if self.wheels.climb is not None:
                self.wheels.climb.reset(ids)
        self.strength[ids] = 0
        if self.pose is not None:
            self.pose.reset(ids)
        self.elapsed[ids] = 0
        self.lifted[ids] = False
        self.level[ids] = 4
        self.angles[ids] = 0
        self.command[ids] = 0

    def begin(self, j, begin):
        self.level.masked_fill_(begin, 4 if self.off else j.level - 1)
        self.lifted.masked_fill_(begin, False)

    def blend(self, j, action):
        # The nominal crouch uses a configurable cosine ramp. A knee spring offset supports
        # the loaded stance. Unload the wheels before starting to tuck.
        p = j.phase
        low, neutral, high = j.cfg["heights_m"]
        t = self.elapsed
        ramp = 0.5 - 0.5 * torch.cos(math.pi * ((t + 0.02) / j.cfg.get("preload_ramp_s", .16)).clamp_max(1))
        height = torch.where(p == 1, neutral + (low - neutral) * ramp, neutral)
        height = torch.where(p == 2, high, height)
        height = torch.where(p == 3, torch.where(j.vz > 0, 0.17, 0.19), height)
        height = torch.where(p == 4, 0.18, height)
        height = torch.where(p == 5, 0.18 + (neutral - 0.18) * ramp, height)
        assist, scale = self.table[self.level].unbind(1)
        if self.pose is not None:
            height, assist, scale = self.pose.apply(j, self, height, assist, scale)
        if self.demo is not None:
            assist = assist * self.fade
            scale = 1 - (1 - scale) * self.fade
        if "universal" in j.cfg:
            # A separate draw keeps the solo probability independent of heading.
            solo=j.solo.gather(1,j.applied_slot[:,None]).squeeze(1)
            allowed=(j.task==1)|(j.task==2)|(((j.task==4)|(j.task==5)) & ~solo)
            assist=torch.where(allowed,assist,0.)
            scale=torch.where(allowed,scale,1.)
            if hasattr(self, "jump_factor"):
                jumping = ((j.task == 4) | (j.task == 5)) & (p > 0)
                gain = 0. if self.off or j.manual else self.jump_factor
                amount = (~solo).float() * gain
                assist = torch.where(jumping, amount, assist)
                scale = torch.where(jumping, 1 - .85 * amount, scale)
        self.strength.copy_(assist if self.pose is not None else assist * (p > 0))
        hip = torch.acos(
            ((height - HEIGHT_OFFSET) / (2 * j.cfg["link_m"])).clamp(-1, 1)
        ) - math.radians(50)
        knee = -2 * hip + torch.where(p == 3, 0.0, 0.75 / 12)
        hip = torch.where(p == 2, -0.54 * self.bounds[1, 0], hip)
        knee = torch.where(p == 2, j.cfg.get("push_knee_fraction", .999) * self.bounds[0, 1], knee)
        ref = torch.stack((hip, knee, hip, knee), 1)
        self.angles.copy_(ref)
        ref = ref / torch.where(ref < 0, self.bounds[1], self.bounds[0])
        if self.demo is not None:
            # Keep targets through auto-reset until process_env_step consumes them.
            pose = (
                (p == 0)
                & (j.xyz[:, 2] <= 0.5)
                & (j.xyz[:, 2] != 0.2)
                & (j.xyz[:, :2].norm(dim=1) <= 1e-5)
            )
            moving = (p == 0) & (j.xyz[:, 2] <= 0.5) & (j.xyz[:, :2].norm(dim=1) > 1e-5)
            self.demo[:, :4].copy_(ref.clamp(-1, 1))
            # Signed phase tag for Jump Mix only. Negative marks thrust.
            jump = torch.where(p == 2, -1., (p > 0).float()) if hasattr(self, "jump_factor") else p > 0
            self.demo[:, 4:].copy_(torch.stack((pose, jump, moving, height), 1))
        legs = action[:, self.slots]
        mixed = (assist[:, None] * ref + scale[:, None] * legs).clamp(-1, 1)
        active = (p > 0) | (assist > 0) if self.pose is not None else p > 0
        legs = torch.where(active[:, None], mixed, legs)
        if self.pose is not None:
            self.pose.delta.copy_((legs - self.pose.previous).square().mean(1))
            self.pose.previous.copy_(legs)
        action[:, self.slots] = legs
        self.command.copy_(legs * torch.where(legs < 0, self.bounds[1], self.bounds[0]))
        if self.wheels is not None:
            self.wheels.apply(j, action, self.off)
            if self.wheels.jump_gains is not None and hasattr(self, "jump_factor"):
                self.wheels.stabilize_jump(
                    j, action, solo, gain, self.robot_data,
                    allow_launch=not (self.off or j.manual or getattr(j, "evaluation", False)),
                )
        if getattr(j, "get_up", None) and "slew_deg_s" in j.get_up:
            from .get_up import guide_rise
            guide_rise(j, self, action, solo)
        if (hasattr(j, "ditch") and j.ditch.assist and not j.manual
                and not getattr(j, "evaluation", False) and self.demo is not None):
            j.ditch.help_push(j, action, self)
        return action
