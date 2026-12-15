import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from steadybot.training.mjlab_pipeline.pursuit_stages import PursuitStages
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program


@pytest.mark.parametrize("mix", [0., .95, 1.])
def test_split_tracking_rewards_slow_final_approach_without_balance(mix):
    settings = load_scenario_program(Path("modes/reach_point_split/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    stages = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4")
    stages.mix = mix
    stages.previous_angle.copy_(data.heading_w - .39 * env.step_dt)
    stages.best_distance.copy_(radius)
    stages.best_distance[0] += .03 * env.step_dt
    stages.update(env, path, z + 4)
    terms = dict(stages.groups, failure_termination=z)
    tracking = sum(terms[k] for k in settings["ppo_objectives"]["tracking"])
    assert tracking[6] > tracking[0] > tracking[1] > 0
    assert (tracking[2:5] < 0).all()
    assert stages.good.tolist() == [0, 0, 0, 0, 0, 0, 1]


def test_heading_and_orbit_costs_are_symmetric_and_fade_inside_goal():
    from steadybot.training.mjlab_pipeline.pursuit_stages import alignment_cost

    goal = json.loads(Path("modes/reach_point/scenario.json").read_text())["stationary_target"]
    distance = torch.tensor([.7, .7, .7, .7, .175, .1, 0., 2.])
    error = torch.stack((distance, torch.zeros_like(distance)), 1)
    bearing = torch.tensor([0., torch.pi/2, -torch.pi/2, torch.pi, torch.pi, torch.pi, 0., torch.pi])
    velocity = torch.tensor([[.3, .5], [0., .5], [0., -.5], [0., 0.],
                             [0., .5], [0., .5], [0., .5], [0., .5]])
    heading, orbit = alignment_cost(error, velocity, bearing, distance, goal)
    torch.testing.assert_close(heading, torch.tensor([0., .15, .15, .30, .15, 0., 0., .06]))
    torch.testing.assert_close(orbit, torch.tensor([0., .30, .30, 0., .15, 0., 0., 0.]))


def test_stopping_cost_allows_braking_and_penalizes_orbit_in_both_directions():
    from steadybot.training.mjlab_pipeline.pursuit_stages import stopping_cost

    goal = json.loads(Path("modes/reach_point/scenario.json").read_text())["stationary_target"]
    distance = torch.tensor([.1, .2, .7, .1, .1, .1, .2, .2])
    speed = torch.tensor([.08, .14, .9, .31, .31, .31, .27, .27])
    yaw = torch.tensor([.25, .4, 3., 2.64, -2.64, 0., 2.7, 0.])
    cost = stopping_cost(distance, speed, yaw, goal)
    torch.testing.assert_close(cost, 2 * stopping_cost(distance, speed, yaw, dict(goal, stopping_multiplier=1)))
    assert not cost[:3].any()
    assert cost[3] == cost[4] and cost[3] > cost[5] > 0
    assert cost[3] > cost[6] > cost[7] > 0


def test_reach_height_cost():
    from steadybot.training.mjlab_pipeline.pursuit_stages import height_cost

    goal = load_scenario_program(Path("modes/reach_point_split/scenario.json")).document["stationary_target"]
    costs = height_cost(torch.tensor([.235, .229, .205, .189, .10]), goal)
    assert not costs[:2].any()
    assert 0 < costs[2] < costs[3] < costs[4] == .35


def test_pursuit_groups_rank_approach_idle_retreat_and_turn():
    weights = json.loads(Path("modes/follow_point_v2/scenario.json").read_text())[
        "group_weights"
    ]
    speed = torch.tensor([0.6, 0.0, -0.6, 0.0])
    zero = torch.zeros_like(speed)
    data = SimpleNamespace(
        heading_w=zero,
        root_link_lin_vel_b=torch.stack((speed, zero, zero), 1),
        root_link_ang_vel_b=torch.stack(
            (zero, zero, torch.tensor([0.0, 0.0, 0.0, 1.0])), 1
        ),
        projected_gravity_b=torch.stack((zero, zero, zero - 1), 1),
    )
    data.root_link_lin_vel_w = data.root_link_lin_vel_b
    actions = torch.zeros(4, 8)
    env = SimpleNamespace(
        num_envs=4,
        step_dt=0.02,
        device="cpu",
        episode_length_buf=torch.ones(4, dtype=torch.long),
        scene={"robot": SimpleNamespace(data=data)},
        action_manager=SimpleNamespace(action=actions, prev_action=actions),
    )
    stages = PursuitStages(env, weights)
    stages.stage.fill_(4)
    stages.previous_angle[-1] = torch.pi
    path = SimpleNamespace(
        error=torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [-1.0, 1.0]]),
        velocity=torch.zeros(4, 2),
        approach_speed=speed,
        command=torch.stack((torch.tensor([0.6, 0.6, 0.6, 0.0]), zero, zero), 1),
        end_time=zero + 35,
        distance=zero + 2,
    )
    for _ in range(16):
        stages.previous_angle[-1] = torch.pi
        stages.update(env, path, zero + 4)
    total = sum(stages.groups.values())
    assert total[0] > 0 > total[1] > total[2]
    assert total[3] > total[1]


def test_curriculum_promotes_after_three_windows_and_demotes():
    ids = torch.arange(2048)
    env = SimpleNamespace(
        num_envs=len(ids),
        step_dt=0.02,
        device="cpu",
        episode_length_buf=ids + 1,
        last_episode_outcome=torch.ones_like(ids),
    )
    stages = PursuitStages(env, {})
    for _ in range(2):
        stages.record(env, ids)
    assert stages.level == 1
    stages.record(env, ids)
    assert stages.level == 2
    stages.stage.fill_(2)
    env.last_episode_outcome.fill_(4)
    for _ in range(3):
        stages.record(env, ids)
    assert stages.level == 1


def test_staged_encoder_and_zero_projection_transfer():
    from unittest.mock import patch
    from steadybot.training.mjlab_pipeline import mdp
    from steadybot.training.mjlab_pipeline.transformer import PursuitEmbedding

    joints = torch.zeros(2, 8)
    joints[:, 2] = joints[:, 6] = torch.tensor([4.0, -4.0])
    with patch.object(mdp, "joint_velocities_8d", return_value=joints):
        torch.testing.assert_close(
            mdp.encoder_forward_speed(None, forward_sign=1.0).flatten(),
            torch.tensor([0.3, -0.3]),
        )
        torch.testing.assert_close(
            mdp.encoder_forward_speed(None).flatten(), torch.tensor([-0.3, 0.3])
        )
    embedding = PursuitEmbedding(53)
    x = torch.randn(4, 53)
    torch.testing.assert_close(
        embedding(torch.cat((x, torch.randn(4, 6)), 1)), embedding[1](embedding[0](x))
    )


def test_leg_posture_allows_both_directions_in_turns_and_after_external_push():
    from steadybot.training.mjlab_pipeline.pursuit_stages import leg_posture_cost

    cfg = {"neutral_deg": 2, "maneuver_deg": 8, "weight": .1}
    angles = torch.tensor([0., 2., 5., 8., -8.])
    zeros = torch.zeros_like(angles)
    torch.testing.assert_close(leg_posture_cost(angles, zeros, zeros, cfg),
                               torch.tensor([0., 0., .025, .1, .1]))
    for yaw in (-1., 1.):
        assert not leg_posture_cost(angles, zeros + yaw, zeros, cfg).any()
    assert not leg_posture_cost(angles, zeros, zeros + .6, cfg).any()

@pytest.mark.parametrize("initial_mix", [0., 1.])
def test_reach_trajectories_and_mastery(initial_mix):
    import math
    settings = json.loads(Path("modes/reach_point/scenario.json").read_text())
    # Successful drive, idle, useful turn, transverse motion, rocking, repeated entries.
    zero = torch.zeros(6)
    vel = torch.zeros(6, 3)
    gravity = torch.stack((zero, zero, zero - 1), dim=1)
    data = SimpleNamespace(heading_w=zero.clone(), projected_gravity_b=gravity,
                           root_link_pos_w=torch.stack((zero, zero, zero + .235), 1),
                           root_link_lin_vel_b=vel, root_link_lin_vel_w=vel,
                           root_link_ang_vel_b=torch.zeros_like(vel))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, step_dt=.02,
                          num_envs=6, device="cpu", episode_length_buf=torch.ones(6, dtype=torch.long),
                          action_manager=SimpleNamespace(action=vel, prev_action=vel))
    path = SimpleNamespace(distance=zero + 1.6, velocity=vel[:, :2], end_time=zero + 30,
                           command=vel, stationary=settings["stationary_target"], fallen=zero.bool())
    stage = PursuitStages(env, settings["group_weights"], adaptive_reach=settings["adaptive_reach_rewards"])
    stage.start_distance.fill_(1.6)
    stage.best_distance.fill_(1.6)
    stage.previous_angle[2] = math.pi
    # Same bearing and forward speed as the dashboard, only closing speed varies.
    data.heading_w.fill_(math.radians(62))
    vel[:, 0] = .41
    path.distance.fill_(2.14)
    path.error = torch.stack((path.distance, zero), dim=1)
    path.approach_speed = torch.tensor([.36, .12, .08, 0., -.1, .36])
    probe = PursuitStages(env, settings["group_weights"], adaptive_reach=settings["adaptive_reach_rewards"])
    for mix in (0., 1.):
        probe.mix = mix
        probe.previous_angle.fill_(math.radians(62))
        probe.best_distance = path.distance + path.approach_speed * env.step_dt
        probe.best_distance[-1] = 2.0  # Retracing an already rewarded stretch.
        probe.update(env, path, zero + 4)
        tracking = sum(probe.groups.values()) - probe.groups["balance"]
        assert tracking[0] > tracking[1] > tracking[2] > 0 > tracking[3]
        assert tracking[4] < 0 < tracking[-1] < tracking[0]
    boosted = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4",
                            far_speed_reward_boost=settings["far_speed_reward_boost"])
    data.heading_w.zero_()
    path.distance[:] = torch.tensor([2., 2., .35, .85, 2., 2.])
    path.approach_speed[:] = torch.tensor([.85, .425, .3, .45, -.2, 0.])
    vel[:, 0] = path.approach_speed
    path.error = torch.stack((path.distance, zero), dim=1)
    boosted.previous_motion.copy_(probe.previous_motion)
    for candidate in (probe, boosted):
        candidate.mix = initial_mix
        candidate.update(env, path, zero + 4)
    base = probe.groups["movement"]
    expected_gain = torch.tensor([.5, .25, 0., .5 * .5 * .45 / .85, 0., 0.])
    torch.testing.assert_close(boosted.groups["movement"], base + base.clamp_min(0) * expected_gain)
    assert base[0] > base[1] > 0
    # Matching the requested speed stops paying at the braking radius.
    path.distance[:] = torch.tensor([.35, .60, .69, .70, .71, 1.])
    path.error = torch.stack((path.distance, zero), dim=1)
    path.approach_speed = .06 + .8 * (path.distance - .1)
    vel[:, 0] = path.approach_speed
    boosted.previous_motion.zero_()
    boosted.update(env, path, zero + 5)
    movement = boosted.groups["movement"]
    assert not movement[:4].any()
    assert 0 < movement[4] < movement[5]
    # A slow correction still earns progress credit, without a speed bonus.
    path.distance.fill_(.21)
    path.approach_speed.fill_(.04)
    vel[:, 0] = .04
    probe.best_distance.fill_(.08)
    data.heading_w.zero_()
    probe.update(env, path, zero + 6)
    assert (probe.groups["pursuit"] > 0).all() and not probe.groups["movement"].any()
    # A previous visit paid for 10 steps. Stopping again earns zero until step 11.
    probe.good.zero_()
    probe.best_hold.fill_(10)
    path.distance.fill_(.09)
    vel.zero_()
    for _ in range(10):
        probe.update(env, path, zero + 6)
        assert not probe.groups["movement"].any() and not probe.groups["pursuit"].any()
    probe.update(env, path, zero + 6)
    credit = probe.groups["movement"] + probe.groups["pursuit"]
    torch.testing.assert_close(credit, zero + .6 + .6 * (.5 + .5 * 11 / 100))
    probe.update(env, path, zero + 6)
    assert (probe.groups["movement"] + probe.groups["pursuit"] > credit).all()
    # Tangential motion at constant speed cannot earn braking or holding credit.
    vel[:, 1] = .3
    for _ in range(2):
        probe.update(env, path, zero + 6)
    assert not probe.good.any() and not probe.groups["movement"].any()
    assert (probe.groups["pursuit"] < 0).all()
    vel[:, 1] = .2
    probe.update(env, path, zero + 6)
    assert (probe.groups["movement"] > 0).all()
    # Four worlds take identical paths up to their first entry. Then one
    # stops, one overshoots and returns, one departs and waits, one orbits.
    data.heading_w.zero_()
    routes = PursuitStages(env, settings["group_weights"], adaptive_reach=settings["adaptive_reach_rewards"])
    routes.mix = initial_mix
    routes.start_distance.fill_(1.6)
    routes.best_distance.fill_(1.6)
    path.distance.fill_(1.6)
    scores = torch.zeros(2, 6)
    ended = torch.zeros_like(zero, dtype=torch.bool)
    for i in range(400):
        previous = path.distance.clone()
        path.distance.fill_(max(.09, 1.6 - .012 * (i + 1)))
        away = max(float(path.distance[0]), min(.24, .09 + .006 * max(0, i - 126)))
        path.distance[1] = max(.09, away - .006 * max(0, i - 151))
        path.distance[2] = away
        path.approach_speed = (previous - path.distance) / env.step_dt
        path.error = torch.stack((path.distance, zero), dim=1)
        vel[:, 0] = path.approach_speed
        vel[:, 1] = 0
        if i >= 126:
            vel[3, 1] = .3
        done = routes.update(env, path, zero + i * env.step_dt)
        total = sum(routes.groups.values())
        scores += torch.stack((total, total - routes.groups["balance"])) * ~ended * env.step_dt
        ended |= done
    assert ended[:4].tolist() == [True, True, False, False]
    assert (scores[:, 0] > scores[:, 1]).all(), scores
    assert (scores[:, 1:2] > scores[:, 2:4]).all(), scores
    data.heading_w.zero_()
    vel.zero_()
    path.distance.fill_(1.6)
    sums = torch.zeros(2, 6)
    finished = zero.bool()
    for i in range(1, 1501):
        t = i * env.step_dt
        previous = path.distance.clone()
        path.distance[0] = max(.08, 1.6 - .7*t)
        path.distance[4] = 1.6 + .1*math.sin(4*t)
        path.distance[5] = max(.08, 1.6 - .7*t) if t < 2 else .1 + .03*math.sin(4*t)
        path.approach_speed = (previous - path.distance) / env.step_dt
        vel[:, 0] = path.approach_speed
        vel[3, 0] = .7
        data.heading_w[2] = max(0., math.pi - t)
        data.root_link_ang_vel_b[2, 2] = -1 if t < math.pi else 0
        path.error = torch.stack((path.distance, zero), dim=1)
        done = stage.update(env, path, zero + t)
        total = sum(stage.groups.values())
        tracking = total - stage.groups["balance"]
        sums += torch.stack((total, tracking)) * ~finished * env.step_dt
        finished |= done
        if i == 30:
            assert stage.groups["direction"][2] > 0
    assert finished.tolist() == [True, False, False, False, False, False]
    assert (sums[:, :1] > sums[:, 1:]).all()
    assert (sums[:, 1] < 0).all()
    assert stage.useful_start[0]
    ids = torch.arange(2048)
    env.episode_length_buf = ids + 1
    stage.useful_start = torch.ones_like(ids, dtype=torch.bool)
    stage.record(env, ids[:1024])
    stage.record(env, ids[1024:])
    assert stage.start_rate == 1 and stage.pending_mix == .1 and stage.mix == 0
    stage.useful_start.zero_()
    stage.record(env, ids)
    assert stage.pending_mix == 0


def _tracking_sample(settings):
    z = torch.zeros(7)
    # Fresh approach, return, parked, circling, retreat, rotating inside, held.
    velocity = torch.zeros(7, 3)
    velocity[:, 0] = torch.tensor([.03, .03, 0., 0., -.03, .01, .01])
    velocity[3, 1] = .3
    angular = torch.zeros_like(velocity)
    angular[:, 2] = torch.tensor([.39, .39, 0., .39, 0., .39, .1])
    data = SimpleNamespace(heading_w=z + torch.deg2rad(torch.tensor(16.)),
                           projected_gravity_b=torch.stack((z, z, z - 1), 1),
                           root_link_pos_w=torch.stack((z, z, z + .235), 1),
                           root_link_lin_vel_w=velocity, root_link_lin_vel_b=velocity,
                           root_link_ang_vel_b=angular)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, step_dt=.02,
                          num_envs=7, device="cpu", episode_length_buf=z.long(),
                          action_manager=SimpleNamespace(action=velocity, prev_action=velocity))
    radius = torch.tensor([.153] * 5 + [.02, .02])
    path = SimpleNamespace(distance=radius, error=torch.stack((radius, z), 1),
                           velocity=velocity[:, :2]*0, approach_speed=velocity[:, 0],
                           command=velocity, stationary=settings["stationary_target"],
                           fallen=z.bool(), end_time=z+30)
    return z, env, data, radius, path


def test_terrain_entry_is_once_and_occupancy_is_per_second():
    settings = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    goal = path.stationary
    plain = {k:v for k,v in goal.items() if k not in (
        "first_entry_bonus", "zone_reward_per_s", "level_bonus", "zone_exit_penalty")}
    stages = [PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4") for _ in range(2)]
    for stage in stages:
        stage.best_distance.fill_(1.)
    path.fallen[-1] = True
    for distance, bonus in [(.36, 0.), (.35, .4006), (.2, .0006), (.5, -.4),
                            (.6, 0.), (.3, .0006), (.351, -.4), (.4, 0.)]:
        radius.fill_(distance)
        path.error[:, 0] = radius
        for stage, config in zip(stages, [goal, plain]):
            path.stationary = config
            stage.update(env, path, z + 4)
        delta = (stages[0].groups["pursuit"] - stages[1].groups["pursuit"]) * env.step_dt
        expected = torch.full_like(delta, bonus) if bonus < 0 else (~path.fallen).float() * bonus
        torch.testing.assert_close(delta, expected)
        level = stages[0].groups["balance"] - stages[1].groups["balance"]
        torch.testing.assert_close(level, (~path.fallen).float() * .08)


def test_terrain_stall_window_and_corrections():
    settings = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    stage = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4")
    stage.best_distance.fill_(1.)
    radius.fill_(.46)
    radius[5:] = .35
    for i in range(76):
        radius[0] = .46 - .0006 * i
        path.error[:, 0] = radius
        stage.update(env, path, z + 4)
        if i < 25:
            assert not stage.stall_cost.any()
        if i == 49:
            assert stage.stall_cost[2].item() == pytest.approx(.4)
    assert stage.stall_cost[2] >= .8
    assert sum(stage.groups.values())[2] <= -.04999
    assert not stage.stall_cost[[0, 5, 6]].any()
    data.heading_w[1] -= .02
    data.root_link_ang_vel_b[1, 2] = -.5
    stage.previous_motion[3] = 1.
    stage.previous_planar_speed[3] = .6
    path.approach_speed[3] = .3
    stage.update(env, path, z + 4)
    assert stage.braking[3]
    assert not stage.stall_cost[[1, 3]].any()
    radius[2] = .35
    stage.update(env, path, z + 4)
    assert stage.stall_steps[2] == 0
    radius[2] = .46
    stage.update(env, path, z + 4)
    assert stage.stall_cost[2] == 0


def test_terrain_direction_and_fresh_credit():
    from steadybot.training.mjlab_pipeline.pursuit_stages import travel_direction_xyz
    settings = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    env.pursuit = path
    radius[:] = torch.tensor([.46, .46, .35, .7, 1., 2.5, 15.])
    path.error[:, 0] = radius
    length = travel_direction_xyz(env, 2.5).norm(dim=1)
    assert (length <= 1).all()
    torch.testing.assert_close(length, ((radius - .35) / 2.15).clamp(0, 1).sqrt())
    scores = []
    for multiplier in [2., 1.]:
        stage = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4")
        stage.best_distance.fill_(1.)
        stage.best_distance[1] = .4
        path.stationary["fresh_approach_multiplier"] = multiplier
        stage.update(env, path, z + 4)
        scores.append(stage.groups["pursuit"])
    assert scores[0][0] > scores[1][0]
    torch.testing.assert_close(scores[0][1:], scores[1][1:])


def test_terrain_roll_scales_credits_but_preserves_exit_and_motion_costs():
    settings = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    angles = torch.tensor([4., -8., 12., -16., 20., 25., 0.])
    expected = torch.tensor([1., .75, .40, .10, 0., 0., 1.])
    pitch = torch.tensor(.45)
    data.projected_gravity_b = torch.stack(
        (z + pitch.sin(), -angles.deg2rad().sin()*pitch.cos(), -angles.deg2rad().cos()*pitch.cos()), 1)
    stage = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4")
    stage.best_distance.fill_(1.)
    data.root_link_lin_vel_w.zero_()
    data.root_link_ang_vel_b.zero_()
    stage.update(env, path, z + 4)
    torch.testing.assert_close(stage.body_roll_deg, angles)
    torch.testing.assert_close(stage.body_pitch_deg, z + pitch.rad2deg())
    torch.testing.assert_close(stage.roll_scale, expected)
    for name in ("movement", "pursuit"):
        credit = stage.groups[name]
        assert credit[0] > 0
        torch.testing.assert_close(credit, expected * credit[0])
    radius.fill_(.6)
    path.error[:, 0] = radius
    data.root_link_lin_vel_w[:, 0] = -.3
    stage.update(env, path, z + 5)
    for name in ("movement", "pursuit"):
        cost = stage.groups[name]
        assert cost[0] < 0
        torch.testing.assert_close(cost, cost[0].expand_as(cost))
    assert stage.groups["pursuit"][4] * env.step_dt <= -.4


def test_moving_terrain_speed_and_xyz():
    from steadybot.training.mjlab_pipeline.follow_point import Pursuit
    from steadybot.training.mjlab_pipeline.pursuit_stages import travel_direction_xyz
    doc = load_scenario_program(Path("modes/follow_point_terrain/scenario.json")).document
    n = 128
    ids = torch.arange(n)
    robot = SimpleNamespace(find_bodies=lambda *a, **k: ([0, 1], None),
                            data=SimpleNamespace(heading_w=torch.zeros(n)))
    env = SimpleNamespace(num_envs=n, step_dt=.02, device="cpu", scene={"robot": robot},
                          cfg=SimpleNamespace(auto_reset=True, seed=742), land_region=ids % 4,
                          steadybot_episode_counters=ids * 0, episode_length_buf=ids * 0)
    recovery = doc["pursuit_recovery"]
    paths = []
    for settings in (dict(recovery, speed_scale=1., early_burst_bonus_m_s=0.), recovery):
        path = Pursuit(env, doc["pursuit_limits"], settings, doc["target_spawn_radius_m"])
        path.stages = PursuitStages(env, doc["group_weights"], vary_early_routes=True)
        path.reset(env, ids, torch.zeros(n, 3), torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1))
        paths.append(path)
    from steadybot.training.mjlab_pipeline.follow_point import maneuver_route
    expected = paths[0].maneuvers[:, 3:5] * 1.6
    early = path.stages.stage <= 2
    expected[:, 1] += early * .2
    torch.testing.assert_close(path.maneuvers[:, 3:5], expected)
    def speed(t):
        return maneuver_route(torch.full((n,), t), path.maneuvers, recovery["burst_ramp_s"])[1].norm(dim=1)
    torch.testing.assert_close(speed(6.2), expected[:, 1])
    acceleration = (speed(6.2) - speed(6.0)) / .2
    assert early.any() and acceleration[early].min() >= .999
    assert acceleration[early].max() > 1.7
    env.pursuit = path
    path.error = torch.stack((torch.linspace(0, 5, n), torch.zeros(n)), 1)
    path.distance = path.error.norm(dim=1)
    xyz = travel_direction_xyz(env, doc["full_speed_distance_m"])
    torch.testing.assert_close(xyz[:, 0], (path.distance / 2.5).clamp_max(1).sqrt())
    assert xyz.shape == (n, 3) and (xyz.norm(dim=1) <= 1).all()


def test_stall_outside_braking_band_with_persistent_correction():
    settings = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    z, env, data, radius, path = _tracking_sample(settings)
    stage = PursuitStages(env, settings["group_weights"], adaptive_reach="return_v4")
    radius.fill_(.99)
    radius[2] = 8.
    radius[3] = .35
    for i in range(150):
        radius[4] = 5. - .002 * i
        path.error[:, 0] = radius
        stage.update(env, path, z + 4)
        # Exercise the correction allowance independently of simulated yaw.
        if i == 99:
            assert stage.stall_cost[0] >= .8
    assert stage.stall_cost[2] >= .8
    assert not stage.stall_cost[[3, 4]].any()
    for i in range(125):
        stage.groups = {"pursuit": z.clone()}
        stage._apply_stall_cost(radius, radius > .35, radius > .35, .02, .8)
        if i == 74:
            assert not stage.stall_cost.any()
    assert stage.stall_cost[0] >= .8
