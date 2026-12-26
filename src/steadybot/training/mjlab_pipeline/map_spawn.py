"""Continuous Universal C starts on the compiled MuJoCo heightfield."""
from .hardware import RADIUS, HALF_WIDTH, LINK, LEGS
import math

import torch

from .terrain import HALF, N, STEP
from .world_rng import uniform_batch

EDGE = HALF - 1.0


def inside_map(xy, offset):
    return torch.where((xy + offset).abs() > EDGE, -offset, offset)


def heights(grid, xy):
    # MuJoCo splits each cell along its lower-left to upper-right diagonal.
    if (xy.is_cuda and xy.dtype == torch.float32 and not xy.requires_grad
            and xy.numel() and grid.dtype == torch.float32 and grid.numel() == N * N):
        from .ground_kernel import sample
        return sample(grid, xy)
    uv = ((xy + HALF) / STEP).clamp(0, N - 1)
    cell = uv.long().clamp_max(N - 2)
    a, b = (uv - cell).unbind(-1)
    i = cell[..., 1] * N + cell[..., 0]
    return (grid[i] * (1 - torch.maximum(a, b)) + grid[i + N + 1] * torch.minimum(a, b)
            + grid[i + 1] * (a - b).relu() + grid[i + N] * (b - a).relu())


def direction(yaw):
    return torch.stack((yaw.cos(), yaw.sin()), -1)


def approach(grid, candidates, unit):
    # Prefer a mild approach followed by a steep ascent along the actual route.
    h = heights(grid, candidates)
    foot = heights(grid, candidates + .4 * unit[:, None])
    rise = heights(grid, candidates + 1.5 * unit[:, None]) - foot
    eligible = ((foot - h).abs() < .09) & (rise >= .40)
    first = eligible.int().argmax(1)
    best = (rise - (foot - h).abs()).argmax(1)
    index = torch.where(eligible.any(1), first, best)
    return candidates[torch.arange(len(index), device=index.device), index]


def fit_stance(grid, xy, yaw, half_track=.132):
    # Keep the trunk level. On a severe cross-slope choose a nearby heading
    # with a reachable difference in leg lengths instead of clipping the IK.
    count = 9 if half_track > .132 else 5
    angles = yaw[:, None] + torch.arange(count, device=xy.device) * (math.pi / count)
    side = direction(angles + math.pi / 2)
    dz = (heights(grid, xy[:, None] + half_track * side)
          - heights(grid, xy[:, None] - half_track * side)).abs()
    yaw = torch.where(dz[:, 0] <= .074, yaw, angles.gather(1, dz.argmin(1, keepdim=True))[:, 0])
    forward = direction(yaw)
    side = torch.stack((-forward[:, 1], forward[:, 0]), 1)
    # Sample the lower arc and both rims of each 75 x 18 mm half-cylinder.
    arc = torch.linspace(-.90, .90, 19, device=xy.device)
    lateral = (torch.arange(3, device=xy.device) - 1) * HALF_WIDTH
    lateral = lateral + (half_track * (1 - 2 * torch.arange(2, device=xy.device)))[:, None]
    points = (xy[:, None, None, None] + lateral[None, :, :, None, None] * side[:, None, None, None]
              + (RADIUS * arc.sin())[None, None, None, :, None] * forward[:, None, None, None])
    axle = (heights(grid, points) + RADIUS * arc.cos()).amax((2, 3)) + .0006
    base = axle.mean(1) + LEGS["heights_m"][1] - RADIUS
    # Keep starts within the original stance envelope even with full extension.
    base = torch.minimum(base, axle.amin(1) + .171)
    length = base[:, None] + .05 - axle
    hip = torch.acos((length / (2 * LINK)).clamp(-1, 1)) - math.radians(50)
    joints = torch.stack((torch.zeros_like(hip), hip, -2 * hip), 2).flatten(1)
    return base, yaw, joints


def warming_up(env, cfg):
    return (getattr(env, "ppo_updates", 0) < cfg.get("map_spawn", {}).get("stand_updates", 0)
            and not getattr(getattr(env, "jump", None), "evaluation", False)
            and not getattr(env, "wheel_benchmark", False))


def flat_reach(env, cfg):
    options = cfg.get("map_spawn", {})
    return (options.get("stand_updates", 0) <= getattr(env, "ppo_updates", 0)
            < options.get("flat_until", 0) and not getattr(env, "wheel_benchmark", False))


def ascent_routes(grid):
    # Build once per map without consuming the policy RNG. Verify all segments
    # and both wheel footprints so fit_stance need not rotate the start.
    rng = torch.Generator(device=grid.device).manual_seed(742)
    rows = []
    for _ in range(8):
        r = torch.rand(32768, 3, generator=rng, device=grid.device)
        xy, yaw = (r[:, :2] * 2 - 1) * 123, r[:, 2] * math.tau
        unit = direction(yaw)
        side = direction(yaw + math.pi / 2) * .19
        t = grid.new_tensor([0., .4, .95, 1.5, 2., 2.5])
        h = heights(grid, xy[:, None] + t[None, :, None] * unit[:, None])
        ok = ((h[:, 1] - h[:, 0]).abs() < .09) & (h[:, 3] - h[:, 1] >= .4)
        ok &= (h[:, 1:].diff(dim=1) > .025).all(1)
        ok &= (heights(grid, xy + side) - heights(grid, xy - side)).abs() < .06
        rows.append(torch.cat((xy, yaw[:, None]), 1)[ok])
    routes = torch.cat(rows)
    if not len(routes):
        raise ValueError("No sustained ascents on the training map")
    return routes


def spawn_map(env, ids, positions, orientations, cfg):
    if not hasattr(env, "map_yaw"):
        env.ascent = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.map_yaw = positions.new_zeros(env.num_envs)
        env.land_region = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.push_schedule = positions.new_zeros(env.num_envs, 3)
        robot = env.scene["robot"]
        names = [f"{side}_{joint}_joint" for side in ("left", "right")
                 for joint in ("hip_roll", "hip", "knee")]
        env.map_joints = torch.tensor([robot.joint_names.index(name) for name in names], device=env.device)
    if not hasattr(env, "ground_grid"):
        m = env.sim.mj_model
        env.ground_grid = positions.new_tensor(m.hfield_data.reshape(-1) * m.hfield_size[0, 2])
    grid = env.ground_grid
    counters = env.steadybot_episode_counters[ids]
    r = uniform_batch(env, ids, counters, 1972, 0., 1., (8,))
    yaw = 2 * torch.atan2(orientations[:, 3], orientations[:, 0])
    env.map_yaw[ids] = yaw
    xy = (2 * r[:, 3:5] - 1) * EDGE
    stand = warming_up(env, cfg)
    scheduled = "stand_updates" in cfg["map_spawn"]
    env.ascent[ids] = False
    flat = flat_reach(env, cfg)
    if stand or flat or ("ditch" in cfg and "mopd" not in cfg):
        # The entire 15 m route fits in the central +/-28 m plateau.
        xy *= 8 / EDGE
        if flat:
            samples = uniform_batch(env, ids, counters, 8621, 0., 1., (3,))
    elif cfg["focus"] == "jump_mix":
        xy = torch.where((r[:, :1] < .5), xy * (8 / EDGE), xy)
        fraction = cfg["map_spawn"]["uphill_fraction"]
        jump = getattr(env, "jump", None)
        groups = getattr(jump, "jump_groups", None)
        if fraction and groups is not None and not getattr(jump, "evaluation", False):
            from .jump_mix import MOVING
            if not hasattr(env, "ascent_routes"):
                env.ascent_routes = ascent_routes(grid)
            routes = env.ascent_routes
            draw = uniform_batch(env, ids, counters, 1987, 0., 1.)
            pick = (groups[ids] == MOVING) & (draw < fraction)
            chosen = routes[(r[:, 7] * len(routes)).long().clamp_max(len(routes)-1)]
            env.ascent[ids] = pick
            xy = torch.where(pick[:, None], chosen[:, :2], xy)
            yaw = torch.where(pick, chosen[:, 2], yaw)
            env.map_yaw[ids] = yaw
    else:
        samples = uniform_batch(env, ids, counters, 8621, 0., 1., (3,))
        unit = direction(yaw + (2 * samples[:, 2] - 1) * math.pi)
        pick = r[:, 0] < cfg["map_spawn"]["uphill_fraction"]
        if scheduled:
            if not hasattr(env, "ascent_routes"):
                env.ascent_routes = ascent_routes(grid)
            routes = env.ascent_routes
            chosen = routes[(r[:, 7] * len(routes)).long().clamp_max(len(routes)-1)]
            env.ascent[ids] = pick
            xy = torch.where(pick[:, None], chosen[:, :2], xy)
            yaw = torch.where(pick, chosen[:, 2], yaw)
            env.map_yaw[ids] = yaw
        else:
            candidates = uniform_batch(env, ids[pick], counters[pick], 1983, -112., 112., (512, 2))
            xy[pick] = approach(grid, candidates, unit[pick])
    if "ditch" in cfg:
        on_bank = env.jump.ditch.active[ids]
        xy = torch.where(on_bank[:, None], 0., xy)
        yaw = torch.where(on_bank, 0., yaw)
        env.ascent[ids] &= ~on_bank
    from .robot import HALF_TRACKS
    half_track = HALF_TRACKS[cfg.get("geometry", "legacy")]
    # The Stand curriculum samples only the central 8 m square. Validate
    # the flat patch once per map and reuse its exact wheel fit for all yaws.
    if (stand or flat) and half_track + HALF_WIDTH + RADIUS + STEP < 2:
        if getattr(env, "_stance_grid", None) is not grid:
            mid, span = N // 2, math.ceil(10 / STEP)
            patch = grid.view(N, N)[mid-span:mid+span+1, mid-span:mid+span+1]
            env._stance_grid = grid
            env._flat_fit = None
            if not torch.count_nonzero(patch).item():
                base0, _, joints0 = fit_stance(grid, xy.new_zeros(1, 2), yaw.new_zeros(1), half_track)
                env._flat_fit = base0, joints0
        if env._flat_fit is not None:
            base = env._flat_fit[0].expand(len(ids))
            joints = env._flat_fit[1].expand(len(ids), -1).contiguous()
        else:
            base, yaw, joints = fit_stance(grid, xy, yaw, half_track)
    else:
        base, yaw, joints = fit_stance(grid, xy, yaw, half_track)
    course = cfg.get("reach_course", {})
    if not stand and cfg["focus"] == "reach_terrain" and getattr(env, "ppo_updates", 0) < course.get("front_only_updates", 0):
        # Fold the full-circle draw into the front hemisphere after edge reflection
        # and terrain fitting. A half-turn preserves both wheel footprints if the
        # left and right IK solutions are exchanged. Keep map_yaw for the target.
        level = getattr(getattr(getattr(env, "jump", None), "skills", None),
                        "reach_level", course.get("min_level", 1) - 1)
        low, high, angle = course["levels"][level]
        radius = low + (high - low) * samples[:, 1]
        theta = env.map_yaw[ids] + (2 * samples[:, 2] - 1) * math.radians(angle)
        offset = inside_map(xy, radius[:, None] * direction(theta))
        reverse = ~env.ascent[ids] & ((offset * direction(yaw)).sum(1) < 0)
        yaw = torch.where(reverse, yaw + math.pi, yaw)
        joints = torch.where(reverse[:, None], joints.roll(3, 1), joints)
    positions[:, :2] = env.scene.env_origins[ids, :2] + xy
    positions[:, 2] = env.scene.env_origins[ids, 2] + base
    orientations.zero_()
    orientations[:, 0], orientations[:, 3] = (.5 * yaw).cos(), (.5 * yaw).sin()
    env.scene["robot"].write_joint_position_to_sim(joints, joint_ids=env.map_joints, env_ids=ids)
    env.land_region[ids] = (xy.abs().amax(1) > 28).long() * 2
    probability = cfg.get("moving_recovery", {}).get("push_probability", .2)
    if stand:
        probability = 0.
    env.push_schedule[ids] = torch.stack((
        torch.where(r[:, 1] < probability, 2 + 8 * r[:, 2], -1.), r[:, 5] * math.tau, r[:, 6]
    ), 1)
