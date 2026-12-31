import numpy as np
import pytest
import torch

from steadybot.training.mjlab_pipeline.paw_env import (
    END_REASONS, REWARD_NAMES, PawEnv, course_command, course_direction, curriculum, gait_parameters,
    next_assist, overspeed_cost, pad_geometry, pad_slip, profile, rocking_cost, route_coordinates,
    scheduled_assist, world_coordinates,
)


def test_stand_transition_and_speed_cap():
    cfg = profile()["curriculum"]
    assert curriculum(cfg, 150) == ("Stand", 0.0)
    assert curriculum(cfg, 151) == ("Walk", .1)
    assert .1 < curriculum(cfg, 1700)[1] < .8
    assert curriculum(cfg, 3500)[1] == pytest.approx(.8)
    assert curriculum(cfg, 10000)[1] == pytest.approx(.8)


def _environment():
    torch.manual_seed(42)
    cfg = profile()
    cfg.update(num_envs=2)
    cfg["sensors"] = dict.fromkeys(cfg["sensors"], 0.)
    return PawEnv(cfg, "cpu")


def test_paw_observations_and_control():
    env = _environment()
    env.radar_draw.fill_(1)
    env.cfg["sensors"]["radar_off_episodes"] = 1.
    env.radar_draw[1] = 0.
    zero = torch.zeros(2, 6)
    for _ in range(50):
        obs, rewards, done, extras = env.step(zero)
        assert not done.any() and not extras["invalid_physics"].any()
    assert obs["actor"].shape == (2, 30) and obs["critic"].shape == (2, 42)
    assert env.contacts.all() and (rewards > 0).all()
    assert (env.qpos[:, 2] - .2).abs().max() < .005
    assert (obs["actor"][:, 2] - 9.81).abs().max() < .5
    assert torch.equal(obs["actor"][:, :6], env.data.sensordata[:, env.imu])
    assert obs["actor"][0, 26] == 1 and not obs["actor"][1, 24:27].any()
    assert torch.equal(obs["actor"][:, 6:24:3], env.qpos[:, env.q_ids][:, [0, 3, 1, 4, 2, 5]])
    assert torch.equal(obs["actor"][:, 7:24:3], env.qvel[:, env.v_ids][:, [0, 3, 1, 4, 2, 5]])
    assert not obs["actor"][:, 27:29].any()
    env.set_iteration(3500)
    env.walk_draw[:] = torch.tensor([.999, 0.])
    raw = torch.ones_like(zero)
    obs, *_ = env.step(raw)
    assert obs["actor"][0, 27] > 0 and obs["actor"][1, 27] == 0
    assert not env.applied_action.any()
    obs, *_ = env.step(zero)
    assert torch.equal(env.applied_action, raw.tanh())
    assert (env.ctrl.abs() <= env.limit).all()
    assert ((env.ctrl * env.qvel[:, env.v_ids]).abs() <= env.power + 1).all()


def test_timeout_resets_only_the_finished_robot():
    env = _environment()
    env.age[0] = env.episode_steps - 1
    raw = torch.full((2, 6), .25)
    obs, reward, done, extras = env.step(raw)
    assert done.tolist() == extras["time_outs"].tolist() == [True, False]
    assert env.age.tolist() == [0, 1]
    assert not obs["actor"][0, 8:24:3].any()
    assert torch.equal(env.previous[1], raw[1].tanh())
    assert reward[0] > 0 and env.score[0] == 0
    assert env.episode.tolist() == [2, 1]
    assert END_REASONS[int(env.last_end[0, 0])] == "Time limit"
    assert env.last_end[0, 2] == reward[0]
    assert not env.totals[0].any()
    env.step(torch.zeros_like(raw))
    assert not env.applied_action[0].any()
    assert torch.equal(env.applied_action[1], raw[1].tanh())


def test_fall_is_terminal_and_not_a_timeout():
    env = _environment()
    env.qpos[0, 3:7] = torch.tensor([.7071068, 0., .7071068, 0.])
    env.qpos[0, 2] = .45
    _, reward, done, extras = env.step(torch.zeros(2, 6))
    assert done.tolist() == [True, False]
    assert not extras["time_outs"].any()
    assert reward[0] == -env.cfg["rewards"]["fall"]
    assert env.age[0] == 0


def test_heading_follows_robot_and_ignores_vertical_velocity():
    env = _environment()
    env.qpos[0, 3:7] = torch.tensor([.7071068, 0., 0., .7071068])
    env.qvel[0, :3] = torch.tensor([0., .6, .9])
    env._state()
    assert torch.allclose(env.horizontal[0], torch.tensor([.6, 0.]), atol=1e-6)


def test_tilted_pad_lowest_edge_and_stationary_pivot():
    half = torch.tensor([.011, .009, .0035])
    c, s = torch.tensor(.35).cos(), torch.tensor(.35).sin()
    axes = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    centre = torch.tensor([0., 0., half[0] * s + half[2] * c])
    gap, local = pad_geometry(centre, axes, half)
    assert gap.item() == pytest.approx(0., abs=1e-8)
    previous_xy = (centre + axes @ local - local)[:2]
    slip = pad_slip(centre, axes, local, previous_xy, torch.eye(3)[:2], .02)
    assert slip.item() == pytest.approx(0., abs=1e-6)


def test_residual_applies_only_to_walking_and_preserves_ppo_sample():
    env = _environment()
    env.set_iteration(275)
    env.age.fill_(40)
    env.command[1, 0] = .10
    raw = torch.full((2, 6), .2)
    before = raw.clone()
    combined = env.compose(raw)
    assert torch.equal(raw, before)
    assert env.assist.tolist() == [0., 1.]
    assert not env.reference[0].any() and env.reference[1].abs().sum() > .1
    torch.testing.assert_close(combined[0], raw[0].tanh())
    scale = env.cfg["residual"]["correction_scale"]
    assert scale > .25
    torch.testing.assert_close(combined[1], env.reference[1] + scale * raw[1].tanh())
    obs, *_ = env.step(raw)
    torch.testing.assert_close(obs["actor"][:, 8:24:3], combined[:, [0, 3, 1, 4, 2, 5]])
    env.cfg["residual"]["enabled"] = False
    torch.testing.assert_close(env.compose(raw), raw.tanh())


def test_adaptive_gait_is_bounded_and_integrates_phase_per_world():
    env = _environment()
    cfg = env.cfg["residual"]
    speeds = torch.tensor([0., .12, .22, .40, .80])
    hz, stride, roll = gait_parameters(speeds, cfg)
    for values in (hz, stride, roll):
        assert values[0] == 0
        assert values[1] > 0 and values[1] != values[2]
        assert values[-1] == values[-2]
    assert hz[2] > hz[1] and stride[2] > stride[1]
    env.set_iteration(775)
    raw = torch.zeros(2, 6)
    for command in ([.12, .22], [.30, .14]):
        env.command[:, 0] = torch.tensor(command)
        before = env.phase.clone()
        env.compose(raw)
        torch.testing.assert_close(env.phase, before)
        env.step(raw)
        torch.testing.assert_close(env.phase, (before + 2 * torch.pi * env.step_dt * env.gait_hz) % (2 * torch.pi))
    right = env.phase[1].clone()
    env._reset(torch.tensor([0]))
    assert env.phase[0].item() == pytest.approx(cfg["phase_rad"])
    assert env.gait_hz[0] == env.stride_scale[0] == env.roll_scale[0] == 0
    torch.testing.assert_close(env.phase[1], right)


def test_fading_reference_yields_full_policy_authority_without_changing_samples():
    env = _environment()
    gait = env.cfg["residual"]
    env.command[1, 0] = .2
    env.age.fill_(40)
    sample = torch.full((2, 6), .25)
    original = sample.clone()
    env.set_iteration(1525)
    env.compose(sample)
    base = env.correction[1].item()
    env.set_iteration(2025)
    sent = env.compose(sample)
    assert env.assist.tolist() == pytest.approx([0., .8])
    assert env.correction.tolist() == pytest.approx([1., .2 + .8 * base])
    torch.testing.assert_close(sent[0], sample[0].tanh())
    torch.testing.assert_close(sent[1], (.8 * env.reference[1] + (.2 + .8 * base) * sample[1].tanh()).clamp(-1, 1))
    env.set_iteration(gait["fade"]["end_iteration"])
    torch.testing.assert_close(env.compose(sample), sample.tanh())
    assert not env.assist.any() and not env.reference.any()
    torch.testing.assert_close(sample, original)


def test_fade_holds_or_recovers_if_walking_stops_and_resumes_gradually():
    gait = profile()["residual"]
    assert [scheduled_assist(gait, i) for i in [1, 1525, 1775, 2025, 9000, 10000]] == pytest.approx(
        [1., 1., .90, .80, 0., 0.])
    assert next_assist(gait, 1550, .99, .18, .22, 4.) == pytest.approx(.9896)
    assert next_assist(gait, 1550, .99, .11, .22, 4.) == .99
    assert next_assist(gait, 1550, .99, .18, .22, 1.8) == .99
    assert next_assist(gait, 1550, .99, 0., .22, 0.) > .99
    assert next_assist(gait, 1550, .99, 0., 0., 0.) == .99
    assert .999 < next_assist(gait, 2000, 1., .18, .22, 4.) < 1.
    assert 0 < next_assist(gait, 9100, .01, .18, .22, 4.) < .01
    env = _environment()
    env.set_iteration(9001, assistance=.04)
    assert env.assistance == .04
    with pytest.raises(ValueError):
        env.set_iteration(1551, assistance=-.01)


def test_walk_overspeed_only_charges_filtered_positive_excess_along_course():
    env = _environment()
    cfg = env.cfg["rewards"]
    free = cfg["overspeed_free_m_s"]
    costs = overspeed_cost(torch.tensor([0., free, free + .02, free + .05, 2.]), cfg)
    assert costs[0] == costs[1] == 0 < costs[2] < costs[3] < costs[4] <= cfg["overspeed"]
    env.route[:] = torch.tensor([0., 1.])
    env.qvel[:, :2] = torch.tensor([[.8, .15], [.8, .06]])
    env.command[:, 0] = .12
    env._state()
    raw = torch.zeros_like(env.previous)
    index = REWARD_NAMES.index("Overspeed")
    env._outcome(raw)
    assert not env.reward_parts[:, index].any()  # initial transient
    env.mean_velocity[:] = route_coordinates(env.qvel[:, :2], env.route)
    env._outcome(raw)
    assert env.reward_parts[0, index] < 0 == env.reward_parts[1, index]
    assert env.walk_stats[9].item() == pytest.approx(.03)
    assert env.walk_stats[10] == 1
    torch.testing.assert_close(env.reward, env.reward_parts.sum(1))
    env.command.zero_()
    env._outcome(raw)
    assert not env.reward_parts[:, index].any()


def test_xy_command_corrects_course_and_lateral_error_without_changing_speed_or_z():
    command = torch.tensor([[.2, 0., .2]] * 4 + [[0., 0., .2]])
    heading = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.], [1., 0.]])
    offset = torch.tensor([0., .2, -.2, 0., 5.])
    guide = course_direction(offset, profile()["control"])
    local = course_command(command, heading, guide)
    torch.testing.assert_close(local[:, :2].norm(dim=1), command[:, 0])
    torch.testing.assert_close(local[:, 2], command[:, 2])
    torch.testing.assert_close(local[0], command[0])
    assert local[1, 1] < 0 < local[2, 1]
    torch.testing.assert_close(local[3], torch.tensor([0., -.2, .2]))


def test_steering_uses_local_command_and_persists_only_within_walk():
    env = _environment()
    env.set_iteration(800)
    env.command[:, 0] = .22
    env.age.fill_(40)
    env.qpos[:, 1] = torch.tensor([.15, -.15])
    env._state()
    # Isolate steering from the independently randomized initial pitch rate.
    env.data.sensordata[:, env.imu[4]] = 0.
    env.observations()
    assert env.steer_error[0] < 0 < env.steer_error[1]
    raw = torch.zeros_like(env.previous)
    straight = env.compose(raw).clone()
    assert not env.steer_filtered.any()
    env.step(raw)
    assert env.steer[0] < 0 < env.steer[1]
    assert env.steer.abs().max() <= env.cfg["residual"]["steer_limit"]
    torch.testing.assert_close(env.reference[:, 2::3], straight[:, 2::3])
    torch.testing.assert_close(env.reference.mean(0), straight.mean(0), atol=1e-6, rtol=0.)
    assert not torch.equal(env.reference[0, :2], straight[0, :2])
    env._reset(torch.tensor([0]))
    assert env.steer[0] == env.steer_error[0] == env.steer_filtered[0] == 0
    assert env.steer_filtered[1] > 0
    env.command[1, 0] = 0
    env.step(raw)
    assert env.steer[1] == env.steer_filtered[1] == 0


def test_knee_trim_only_uses_measured_gyro_in_walk_and_resets():
    env = _environment()
    env.set_iteration(775)
    env.command[0, 0] = .2
    env.age.fill_(4)
    env.data.sensordata[:, env.imu[4]] = -1.
    env.observations()
    raw = torch.zeros_like(env.previous)
    env.step(raw)
    gain = env.cfg["residual"]["knee_trim_per_rad"]
    assert env.knee_trim[0] == pytest.approx(-env.step_dt * gain)
    assert env.pitch_motion[1] == env.knee_trim[1] == 0
    torch.testing.assert_close(env.previous, env.reference)
    env._reset(torch.tensor([0]))
    assert env.knee_trim[0] == env.pitch_motion[0] == env.pitch_rate[0] == 0


def test_walk_values_world_progress_and_penalizes_turning_and_drift():
    env = _environment()
    env.command[:, 0] = .22
    env.qpos[1, 1] = .2
    env.qpos[1, 3:7] = torch.tensor([.7071068, 0., 0., .7071068])
    env.qvel[:, :2] = torch.tensor([[.22, 0.], [0., .22]])
    env.mean_velocity[:] = env.qvel[:, :2]
    env._state()
    # Both robots travel forward in their own frame, only one follows the path.
    torch.testing.assert_close(env.horizontal[0], env.horizontal[1])
    env._outcome(torch.zeros_like(env.previous))
    for name in ("Velocity", "Course", "Cross-track"):
        first, second = env.reward_parts[:, REWARD_NAMES.index(name)]
        assert first > second
    assert env.walk_stats[1] == pytest.approx(.22)
    env.command[:, 0] = 0
    env._outcome(torch.zeros_like(env.previous))
    for name in ("Course", "Cross-track"):
        assert not env.reward_parts[:, REWARD_NAMES.index(name)].any()


def test_random_course_rotates_start_and_keeps_each_line_until_reset():
    torch.manual_seed(42)
    cfg = profile()
    cfg["curriculum"]["stand_fraction"] = 0.
    cfg.update(num_envs=32)
    env = PawEnv(cfg, "cpu", 825)
    before = env.route.clone()
    torch.testing.assert_close(env.heading, before, atol=1e-6, rtol=0.)
    torch.testing.assert_close(env.qpos[:, :2], torch.zeros(32, 2))
    assert torch.unique(before.sign(), dim=0).shape[0] == 4
    env.command[:, 0] = .2
    env.qpos[:, :2] = world_coordinates(torch.tensor([[.8, .1]]).expand(32, 2), env.route)
    env.qvel[:, :2] = .2 * env.route
    env._state()
    torch.testing.assert_close(env.cross_track, torch.full((32,), .1))
    expected = torch.tensor([[.8, .1]]).expand(32, 2)
    torch.testing.assert_close(route_coordinates(env.qpos[:, :2], env.route), expected)
    obs = env.observations()
    assert (obs["actor"][:, -2] < 0.).all()
    env._outcome(torch.zeros_like(env.previous))
    assert env.walk_stats[1] == pytest.approx(.2 * 32)
    assert env.walk_stats[7] == pytest.approx(.1 * 32)
    for label in ("Velocity", "Cross-track", "Course"):
        cost = env.reward_parts[:, REWARD_NAMES.index(label)]
        torch.testing.assert_close(cost, cost[0].expand(32), atol=1e-6, rtol=0.)
    env._reset(torch.tensor([0]))
    assert not torch.equal(env.route[0], before[0])
    torch.testing.assert_close(env.route[1:], before[1:])
    assert env.mean_cross_track[0] == 0 < env.mean_cross_track[1]


def test_line_drift_cost_distinguishes_sway_and_releases_on_return():
    env = _environment()
    env.command[:, 0] = .2
    raw = torch.zeros_like(env.previous)
    index = REWARD_NAMES.index("Line drift")
    for i in range(60):
        env.qpos[:, 1] = torch.tensor([.10, .05 if i % 20 < 10 else -.05])
        env._state()
        env._outcome(raw)
        assert env.reward_parts[1, index] == 0
    assert env.reward_parts[0, index] < -.7 * env.step_dt
    env.qpos[:, 1] = .01
    env._state()
    env._outcome(raw)
    assert not env.reward_parts[:, index].any()
    env.qpos[:, 1] = .2
    env.command[:, 0] = 0.
    env._state()
    env._outcome(raw)
    assert not env.reward_parts[:, index].any() and not env.mean_cross_track.any()


def test_walk_speed_rewards_progress_up_to_the_command_only():
    env = _environment()
    env.command[:, 0] = .22
    for slower_or_faster in (.11, .44):
        env.qvel[:, :2] = torch.tensor([[.22, 0.], [slower_or_faster, 0.]])
        env.mean_velocity[:] = env.qvel[:, :2]
        env._outcome(torch.zeros_like(env.previous))
        target, off_target = env.reward_parts[:, REWARD_NAMES.index("Velocity")]
        cfg = env.cfg["rewards"]
        assert target == pytest.approx((cfg["walk_velocity"] + cfg["progress"]) * env.step_dt)
        assert target > off_target > 0


def test_oscillation_penalty_and_rocking_are_separate_and_rewards_sum():
    env = _environment()
    c = env.cfg["rewards"]
    action = torch.full((2, 6), .12)
    index = REWARD_NAMES.index("Oscillation")
    for i, raw in enumerate((action, -action, action)):
        _, reward, done, _ = env.step(raw)
        assert not done.any()
        torch.testing.assert_close(reward, env.reward_parts.sum(1))
        torch.testing.assert_close(env.score, env.totals.sum(1))
        if i < 2:
            assert not env.reward_parts[:, index].any()
    expected = -env.step_dt * c["oscillation"] * 6 * (4 * action[0, 0].tanh()).square()
    torch.testing.assert_close(env.reward_parts[:, index], expected.expand(2))
    rates = torch.tensor([[.3, .4], [.3, .4], [2., 0.]])
    cost = rocking_cost(rates, torch.tensor([False, True, True]), c)
    assert cost[2] > cost[0] > cost[1] == 0.


def test_footfalls_and_reset_in_native_solver():
    env = _environment()
    env.set_iteration(275)
    env.walk_draw[:] = torch.tensor([.7, 0.])
    for _ in range(110):
        _, _, done, extras = env.step(torch.zeros(2, 6))
        assert not done.any()
    assert env.step_count[0] >= 3 and env.step_count[1] == 0
    assert env.qpos[0, 0] > .07
    assert extras["walk_stats"][0] == 1
    env.age[0] = env.episode_steps - 1
    env.step(torch.zeros(2, 6))
    assert env.step_count[0] == 0 and env.assist[0] == 0
    assert not env.mean_velocity[0].any()


def test_paw_frame_reports_real_commands_and_step_rewards(tmp_path):
    from steadybot.entrypoints.train_paws import Live
    from steadybot.training.mjlab_pipeline.paw_viewer import movement, reward_table

    env = _environment()
    env.set_iteration(275)
    env.walk_draw[:] = torch.tensor([.7, 0.])
    env.velocity_pair = torch.zeros(2, 6)
    for _ in range(20):
        obs, *_ = env.step(torch.full((2, 6), .06))
    live = Live(tmp_path, 8082, env)
    live.next_launch = float("inf")
    live.publish(env, obs, 275, 40, 40)
    with np.load(tmp_path / "frame.npz", allow_pickle=False) as archive:
        frame = dict(archive)
    assert "Walk" in movement(frame, 0) and "Stand" in movement(frame, 1)
    assert "Oscillation" in reward_table(frame, 0) and "Body rocking" in reward_table(frame, 0)
    np.testing.assert_allclose(frame["terms"].sum(1), frame["reward"], atol=1e-6)
    np.testing.assert_allclose(frame["totals"].sum(1), frame["score"], atol=1e-5)
    sent = (frame["reference"] * frame["assist"][:, None] +
            frame["policy"] * frame["correction"][:, None]).clip(-1, 1)
    np.testing.assert_allclose(frame["actor"][:, 8:24:3], sent[:, [0, 3, 1, 4, 2, 5]], atol=1e-6)
