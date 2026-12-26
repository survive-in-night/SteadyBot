"""Ditch crossing, with a training-only external jump cue and paired solo gates."""
import torch
from .world_rng import uniform_batch

DECK = .4


def add_banks(spec):
    import mujoco
    for side, x in (("near", -3.), ("far", 3.05)):
        spec.body("task_objects").add_geom(
            name=f"dsl_{side}_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[3., 2., DECK / 2], pos=[x, 0., DECK / 2], priority=2,
            solref=[.008, 1], solimp=[.92, .98, .002, .5, 2],
            friction=[1., .004, .0001])
    return spec


class Ditch:
    def __init__(self, env, cfg):
        self.cfg = cfg
        self.level = self.streak = 0
        self.count = round(env.num_envs * cfg.get("fraction", 1.))
        self.active = torch.arange(env.num_envs, device=env.device) < self.count
        self.near_id = env.sim.mj_model.geom("task_objects/dsl_near_floor").id
        self.width = torch.zeros(env.num_envs, device=env.device)
        self.target = self.width.new_tensor(cfg["widths_m"][0])
        self.distance = self.width.new_tensor(cfg["approach_m"][0])
        self.result = torch.full_like(self.width, -1.)
        self.probes = min(128, self.count)
        self.far_id = env.sim.mj_model.geom("task_objects/dsl_far_floor").id
        self.triggered = self.width.bool()
        self.launched = self.width.bool()
        self.crossed = self.width.bool()
        self.best = self.width.clone()
        self.rate = -1.

    def spawn(self, env, ids, positions, orientations):
        rand = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 9762, 0., 1.)
        active = self.active[ids]
        distance = self.distance + .2 * (rand - .5)
        for bank in (self.near_id, self.far_id):
            env.sim.model.geom_pos[ids, bank, 2] = torch.where(active, DECK / 2, -32.)
        old = positions.clone()
        rotation = orientations.clone()
        self.width[ids] = self.target
        env.sim.model.geom_pos[ids, self.far_id, 0] = 3. + self.target
        positions[:, :2] = env.scene.env_origins[ids, :2]
        positions[:, 0] -= distance
        positions[:, 2] += DECK
        orientations.zero_()
        orientations[:, 0] = 1.
        positions.copy_(torch.where(active[:, None], positions, old))
        orientations.copy_(torch.where(active[:, None], orientations, rotation))
        env.push_schedule[ids, 0] = torch.where(active, -1., env.push_schedule[ids, 0])
        self.triggered[ids] = self.launched[ids] = self.crossed[ids] = False
        self.best[ids] = -distance

    def command(self, j, x):
        self.triggered |= x >= -self.cfg["cue_m"]
        j.xyz[:, 2] = torch.where(self.active, torch.where(self.triggered, 1., .2), j.xyz[:, 2])

    def step(self, j, env, fall, gap, landed):
        dt = env.step_dt
        x = env.sim.data.geom_xpos[:, j.wheels, 0] - env.scene.env_origins[:, :1]
        front, rear = x.amax(1), x.amin(1)
        # Both wheels must leave the near bank before crossing the lip.
        self.launched = torch.where(j.departing, front <= 0, self.launched)
        self.launched &= ~(j.left | j.right) | j.touchdown
        self.crossed |= j.touchdown & self.launched & (rear >= self.width)
        failed = (fall | (gap.amin(1) < -.012) | (j.age >= 8.)
                  | ((front > 0) & ~self.launched & ~self.crossed)
                  | (j.touchdown & ~self.crossed) | (landed & ~self.crossed))
        won = landed & self.crossed & (rear >= self.width) & ~failed
        end = won | failed
        progress = torch.minimum(rear, self.width)
        gain = (progress - self.best).clamp(0, .04)
        self.best = torch.maximum(self.best, progress)
        j.terms["travel"] += self.active * (gain * 5 + won.float() * 20) / dt
        j.terms["failure"] -= (failed & ~fall & self.active).float() * 5 / dt
        j.success = torch.where(self.active, won, j.success)
        first = end & (self.width == self.target) & (self.result < 0)
        self.result.copy_(torch.where(first, won.float(), self.result))
        return end

    def advance(self):
        window = self.result[:self.probes]
        if (window < 0).any().item():
            return
        self.rate = window.mean().item()
        self.streak = self.streak + 1 if self.rate >= self.cfg["threshold"] else 0
        self.result.fill_(-1.)
        if self.streak >= self.cfg["windows"] and self.level + 1 < len(self.cfg["widths_m"]):
            self.restore(self.level + 1, 0)
        print(f"[Ditch] solo={self.rate:.1%} next width={self.cfg['widths_m'][self.level]} m", flush=True)

    def restore(self, level, streak):
        self.level, self.streak = level, streak
        self.distance.fill_(self.cfg["approach_m"][level])
        self.target.fill_(self.cfg["widths_m"][level])
        self.result.fill_(-1.)
