"""Shared 256 m heightfield. Each isolated world samples its own route on the map."""
import numpy as np
import torch

from .world_rng import uniform_batch

HALF = 128
N = 2049
STEP = 2 * HALF / (N - 1)


def landscape(seed,universal=False):
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed)
    axis = np.linspace(-HALF, HALF, N, dtype=np.float32)
    y, x = axis[:, None], axis[None, :]
    def noise(spacing):
        side = int(2 * HALF / spacing) + 1
        return zoom(rng.uniform(-1, 1, (side, side)).astype(np.float32), N / side, order=3).clip(-1, 1)

    # Broad ridges and valleys, without periodic ripples on the slopes.
    strength = .45 + .18 * (1 + np.tanh(y / 5)) + .095 * (1 + np.tanh(x / 5))
    hills = noise(6.5)
    relief = 3.6 * hills.clip(min=0) + 2.85 * hills.clip(max=0) + 1.15 * noise(13)
    # Leave broad clearings between ridges for gentle rolling terrain.
    h = strength * relief * np.clip((noise(11) + .60) / .40, 0, 1)
    # Keep scattered launch pads flat for both wheels even on difficult routes.
    j, i = np.mgrid[8:N-8:16, 8:N-8:16]
    j += rng.integers(-4, 5, j.shape)
    i += rng.integers(-4, 5, i.shape)
    # Local corrugations on a subset of hills.
    patch = np.clip((noise(7) - .18) / .32, 0, 1)
    h += patch * (.055 * np.sin(5*x + 2*y + noise(2)) + .025 * noise(.625))
    # Suppress short ripples in the lowlands, then blend in long, shallow
    # undulations before flattening wheel footprints and limiting grades.
    rise = np.maximum(np.abs(h) - .19, 0)
    shoulder = .10
    h = np.sign(h) * np.where(rise < shoulder, rise**2 / (2 * shoulder), rise - shoulder / 2)
    blend = np.clip(1 - np.abs(h) / .55, 0, 1)
    h += .16 * noise(3.75) * blend**2 * (3 - 2*blend)
    if universal:
        # Keep the transition band out of the launch pools. Negative x/y
        # gives gentle hills, negative x/positive y a corrugated sector.
        gentle=np.clip(-x/8,0,1)*np.clip(-y/8,0,1)
        ripple=np.clip(-x/8,0,1)*np.clip(y/8,0,1)
        h=h*(1-.65*gentle)+ripple*(.055*np.sin(6*x+2*y)+.02*noise(.625))
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            h[j+dy, i+dx] = h[j, i]

    # Min/max envelopes limit only over-steep edges. Their midpoint keeps
    # local extrema while bounding both components of each triangle gradient.
    def envelope(v):
        for dim, limit in ((0, .56), (1, .62)):
            ramp = (axis - axis[0]) * limit
            if dim == 0:
                ramp = ramp[:, None]
            v = np.minimum.accumulate(v - ramp, axis=dim) + ramp
            v = np.flip(np.minimum.accumulate(np.flip(v + ramp, dim), axis=dim), dim) - ramp
        return v
    h = .5 * (envelope(h) - envelope(-h))
    return (h - h.min()).astype(np.float32)


# Fraction of resets in easy, medium, difficult and expert regions.
MIX = ((.25, .40, .25, .10), (.20, .35, .30, .15),
       (.15, .25, .35, .25), (.10, .15, .35, .40))


def terrain_spec(seed, universal=False, *, flat=False, recovery=False):
    import mujoco
    # Keep identical collision geometry and height queries on the flat course.
    h = np.zeros((N, N), dtype=np.float32) if flat else landscape(seed, universal=universal)
    if universal and not flat:
        axis=np.abs(np.linspace(-HALF,HALF,N,dtype=np.float32))
        h*=np.clip((np.maximum(axis,axis[:,None])-28)/20,0,1)
    spec = mujoco.MjSpec.from_string(f"""
    <mujoco model="steadybot_dsl_scene">
      <asset><hfield name="land" size="{HALF} {HALF} {1.0 if flat else h.max()} .2" nrow="{N}" ncol="{N}"/></asset>
      <worldbody><body name="task_objects" mocap="true">
        <geom name="dsl_follow_point_floor" type="hfield" hfield="land"
              solref=".008 1" solimp=".92 .98 .002" friction="1 .004 .0001"/>
      </body></worldbody>
    </mujoco>""")
    if universal:
        spec.geoms[0].name="dsl_jump_floor"
        spec.geoms[0].priority=2
    if recovery:
        # Same material as the heightfield. Park below the map until reset.
        spec.body("task_objects").add_geom(
            name="dsl_recovery_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, -32], size=[0, 0, .1], priority=2, solref=[.008, 1],
            solimp=[.92, .98, .002, .5, 2], friction=[1, .004, .0001],
            rgba=[0, 0, 0, 0])
    spec.hfields[0].userdata = h.ravel()
    return spec


def spawn(env, ids, positions):
    # Pick a low-gradient wheel footprint in the region, leaving room for
    # the full 15 m radius in every direction. Use actual compiled heights.
    u=getattr(env,"steadybot_scenario_program",{}).get("jump",{}).get("universal")
    if u and u.get("focus") == "reach_flat":
        if not hasattr(env, "land_region"):
            env.land_region = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            env.push_schedule = positions.new_zeros(env.num_envs, 3)
            env.push_schedule[:, 0] = -1
        positions[:, :2] += uniform_batch(
            env, ids, env.steadybot_episode_counters[ids], 1972, -8., 8., (2,)
        )
        positions[:, 2] += .001
        return
    if not hasattr(env, "land_starts"):
        from scipy.ndimage import maximum_filter, minimum_filter
        m = env.sim.mj_model
        h = m.hfield_data.reshape(N, N) * m.hfield_size[0, 2]
        upper = maximum_filter(h, 5)
        lower = minimum_filter(h, 5)
        y, x = np.mgrid[-HALF:HALF:complex(N), -HALF:HALF:complex(N)]
        ok = (upper - lower < .012) & (abs(x) > 17) & (abs(y) > 17) & (abs(x) < 110) & (abs(y) < 110)
        if u:
            ok &= (np.maximum(abs(x),abs(y))>50)&(abs(x)<100)&(abs(y)<100)
        region = (x > 0).astype(int) + 2 * (y > 0)
        pools = [np.column_stack([a[ok & (region == k)] for a in (x, y, upper)]) for k in range(4)]
        if any(len(pool) == 0 for pool in pools):
            raise ValueError("Missing safe terrain starts")
        env.land_mix = torch.tensor(MIX, device=env.device).cumsum(1)[:, :3].contiguous()
        env.land_counts = torch.tensor([len(p) for p in pools], device=env.device)
        env.land_offsets = env.land_counts.cumsum(0) - env.land_counts
        env.land_starts = torch.tensor(np.concatenate(pools), device=env.device, dtype=positions.dtype)
        env.land_region = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    level = getattr(getattr(getattr(env, "pursuit", None), "stages", None), "level", 1)
    draws = uniform_batch(env, ids, env.steadybot_episode_counters[ids], 1972, 0, 1, (5,))
    region = torch.bucketize(draws[:, 0].contiguous(), env.land_mix[level - 1])
    if not env.cfg.auto_reset:
        region = ids % 4
    if u:
        unlocked=getattr(getattr(getattr(env,"jump",None),"skills",None),"updates",-1)>=0
        r=draws[:,0] if unlocked else draws[:,0]*0
        # Select the rugged (+X, +Y) pool even on the first reset, before
        # curriculum state is restored. Mixed skills also use the flat center.
        if u.get("focus") in ("reach_terrain", "jump_mix"):
            r = torch.full_like(r, .70)
            if u["focus"] == "jump_mix":
                r = torch.where(draws[:, 0] < .5, 0., r)
        if getattr(env, "wheel_benchmark", False):
            # Fixed 32 flat and 96 mountain trials, independent of the curriculum.
            r = torch.where(ids % 128 < 32, 0., .70)
        region=torch.where(r<.60,0,torch.where(r<.80,3,2))
        flat=(r<.35)|(r>=.9)
        slippery=r>=.9
        floor=env.sim.mj_model.geom("task_objects/dsl_jump_floor").id
        friction=env.sim.model.geom_friction
        friction[ids,floor,0]=torch.where(slippery,u["slip"],friction[ids,floor,0])
        if not hasattr(env,"push_schedule"):
            env.push_schedule=positions.new_zeros(env.num_envs,3)
        probability = u.get("moving_recovery", {}).get("push_probability", .2)
        scheduled = (draws[:, 1] < probability) & unlocked
        env.push_schedule[ids] = torch.stack((
            torch.where(scheduled, 2 + 8 * draws[:, 2], -1.), draws[:, 3] * 6.283, draws[:, 4]
        ), 1)
    env.land_region[ids] = region
    counts = env.land_counts
    index = env.land_offsets[region] + (draws[:, 2] * counts[region]).long().minimum(counts[region]-1)
    start=env.land_starts[index]
    if u:
        start=torch.where(flat[:,None],torch.cat(((draws[:,3:]-.5)*16,torch.zeros_like(start[:,2:])),1),start)
        env.land_region[ids]=torch.where(flat,slippery.long()*4,torch.where(r<.60,1,torch.where(r<.80,2,3)))
    positions[:, :3] += start
    positions[:, :2] += (draws[:, 3:] - .5) * .06
    positions[:, 2] += .001


def record(stages, env, ids):
    # Mastery measures all episodes under the current difficulty mixture.
    if len(stages.window) != 4:
        stages.window = [0] * 4
    while ids.numel():
        n = min(len(ids), 2048 - stages.window[0])
        batch, ids = ids[:n], ids[n:]
        outcome = env.last_episode_outcome[batch]
        stages.window[0] += n
        # Keep partial counts on-device until the curriculum needs a vote.
        stages.window[1] = stages.window[1] + (stages.best_distance[batch] <= env.pursuit.stationary["radius_m"]).sum()
        stages.window[2] = stages.window[2] + (outcome == 1).sum()
        stages.window[3] = stages.window[3] + (outcome == 4).sum()
        if stages.window[0] == 2048:
            entered, held, fell = torch.stack(stages.window[1:]).tolist()
            count = stages.window[0]
            vote = int(entered >= .70*count and held >= .15*count and fell < .10*count)
            if entered < .40*count:
                vote = -1
            stages.window = [0] * 4
            stages.streak = stages.streak + vote if vote * stages.streak > 0 else vote
            if abs(stages.streak) >= 2:
                stages.level = max(1, min(4, stages.level + vote))
                stages.streak = 0
                break
