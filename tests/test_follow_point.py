import torch
from pathlib import Path
from types import SimpleNamespace
from steadybot.training.mjlab_pipeline.follow_point import path_table, route, local_command, Pursuit


def test_smooth_route_and_long_movement():
    t = torch.arange(0., 47., .02)
    params = torch.tensor([40., .65, .85, -1., .3, 4., .5, 2.6]).expand(len(t), -1)
    xy, v, stage = route(path_table("cpu"), t, params)
    assert xy[t<=3].abs().max() == 0
    assert v[t>=43].abs().max() == 0
    assert v[(t >= 21) & (t <= 25)].abs().max() == 0
    assert torch.allclose(xy[t == 21], xy[t == 25])
    assert torch.allclose(xy[-1], xy[-100])
    assert (xy.diff(dim=0).norm(dim=1) <= .65*.02 + 1e-5).all()
    assert v.diff(dim=0).norm(dim=1).max() / .02 < .4
    assert torch.allclose(xy.diff(dim=0)/.02, (v[:-1]+v[1:])/2, atol=.001)
    assert set(stage.tolist()) == {0, 1, 2, 3}


def test_local_command_sign_and_stop():
    error=torch.tensor([[0.,1.],[0.,-1.],[-1.,0.],[0.,0.],[1.,0.]])
    cmd=local_command(error,torch.zeros_like(error),torch.zeros(5))
    assert cmd[0,2]>0 and cmd[1,2]<0
    assert cmd[2,0]==0 and cmd[2,2].abs()>1
    assert cmd[3].abs().sum()==0 and cmd[4,0]>0


def test_burst_braking_moving_turn_and_stops():
    from steadybot.training.mjlab_pipeline.follow_point import maneuver_route
    t = torch.arange(0., 40., .02)
    params = torch.tensor([10., 14., 4., .45, .70, 2., 0., -1.9, 1.5]).expand(len(t), -1)
    xy, v, stage = maneuver_route(t, params)
    speed = v.norm(dim=1)
    assert torch.allclose(xy.diff(dim=0)/.02, (v[:-1]+v[1:])/2, atol=.0005)
    assert v.diff(dim=0).norm(dim=1).max()/.02 < .601
    assert speed[stage == 4].max() > .69
    assert torch.allclose(speed[stage == 2], torch.full_like(speed[stage == 2], .25))
    angle = torch.atan2(v[:,1], v[:,0])[stage == 2]
    assert abs(angle[-1]-angle[0]) > 1.85
    assert speed[(t <= 3) | ((t >= 13) & (t <= 17)) | (t >= 31)].max() < 1e-6


def test_short_high_acceleration_burst():
    from steadybot.training.mjlab_pipeline.follow_point import maneuver_route
    t = torch.arange(0., 40., .02, dtype=torch.float64)
    params = t.new_tensor([10., 14., 4., .30, 1.2, .8, 0., -1.9, 1.5]).expand(len(t), -1)
    xy, v, stage = maneuver_route(t, params, .3)
    assert torch.allclose(v[300:316,0], torch.linspace(.3, 1.2, 16, dtype=t.dtype))
    assert torch.allclose(v[315:356,0], torch.full_like(t[315:356], 1.2))
    assert torch.allclose(xy.diff(dim=0)/.02, (v[:-1]+v[1:])/2, atol=.0005)
    assert abs(v[405,0]-.30) < 1e-6


def test_reproducible_independent_paths():
    env=SimpleNamespace(num_envs=4, device="cpu", cfg=SimpleNamespace(seed=42, auto_reset=False),
                        scene={"robot":SimpleNamespace(find_bodies=lambda *a, **k: ([1,2],None))},
                        steadybot_episode_counters=torch.ones(4,dtype=torch.long))
    p=Pursuit(env)
    ids=torch.arange(4)
    p.reset(env,ids,torch.zeros(4,3))
    original=p.params.clone()
    p.reset(env,ids,torch.zeros(4,3))
    assert torch.equal(p.params,original)
    env.steadybot_episode_counters[1]+=1
    p.reset(env,ids[1:2],torch.zeros(1,3))
    assert not torch.equal(p.params[1],original[1])
    assert torch.equal(p.params[[0,2,3]],original[[0,2,3]])


def test_target_accelerates_away_then_stops_for_pursuing_robot():
    from steadybot.training.mjlab_pipeline.follow_point import target_lost
    env = SimpleNamespace(num_envs=2, step_dt=.1, device="cpu",
                          scene={"robot":SimpleNamespace(find_bodies=lambda *a, **k: ([1,2],None))})
    env.pursuit = p = Pursuit(env, {"lost_distance_m":5., "lost_duration_s":5.},
                             {"window_s":1., "closing_speed_m_s":.05, "approach_speed_m_s":.25})
    p.distance = torch.tensor([5., 5.])
    p.approach_speed = torch.tensor([0., .4])
    for step in range(50):
        p.distance += (.7 - p.approach_speed) * env.step_dt
        assert target_lost(env).tolist() == [step == 49, False]
    for _ in range(170):
        p.distance = (p.distance - p.approach_speed * env.step_dt).clamp_min(0)
        assert not target_lost(env)[1]
    assert p.distance[1] < .2


def test_pursuit_rewards_and_terminal_transition_in_ppo_wrapper():
    from steadybot.training.mjlab_pipeline.registration import register_steadybot_tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    mode = Path(__file__).resolve().parents[1] / "modes/follow_point"
    register_steadybot_tasks()
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    apply_scenario_program(cfg, load_scenario_program(mode / "scenario.json"))
    apply_overlay(cfg, agent, load_overlay(mode / "training.json"))
    cfg.scene.num_envs = 5
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        wrapped = RslRlVecEnvWrapper(env)
        path = env.pursuit
        assert ((path.distance >= .2) & (path.distance <= .6)).all()
        assert env.scene["robot"].data.heading_w.std() > .1
        offsets = path.spawn_offset.clone()
        path.origin.copy_(env.scene["robot"].data.body_link_pos_w[:, path.wheels, :2].mean(1))
        # Tiny clearance keeps the sampled distance above each inclusive
        # threshold despite substep motion of the simulated wheels.
        path.origin[:, 0] += torch.tensor([0, .75, 1.001, 2, 5.001], device=device)
        actions = torch.zeros((5, wrapped.num_actions), device=device)
        _, rewards, dones, _ = wrapped.step(actions)
        assert not dones.any()
        assert torch.all(rewards[2:] < 0)
        assert path.positive_scale[0] == 1
        assert 0 < path.positive_scale[1] < 1
        assert path.positive_scale[2:].count_nonzero() == 0
        assert path.lost_steps.tolist() == [0, 0, 0, 0, 1]

        # Compare the PPO reward at identical physical states, varying only
        # the component of wheel-midpoint velocity directed toward the goal.
        original_speed = path.approach_speed.clone()
        totals = []
        for projected in (-.6, 0., .6):
            path.approach_speed.fill_(projected)
            totals.append(env.reward_manager.compute(dt=env.step_dt).clone())
        away, across, toward = totals
        assert torch.all((away[2:] < across[2:]) & (across[2:] < toward[2:]) & (toward[2:] < 0))
        assert away[0] == toward[0]
        path.approach_speed.copy_(original_speed)

        steps = round(5 / env.step_dt)
        path.lost_steps[3:] = steps - 1
        episodes = env.steadybot_episode_counters.clone()
        _, rewards, dones, extras = wrapped.step(actions)
        assert dones.tolist() == [0, 0, 0, 0, 1]
        assert rewards[-1] < 0
        assert not extras["time_outs"][-1]
        assert torch.equal(env.steadybot_episode_counters[:4], episodes[:4])
        assert env.steadybot_episode_counters[-1] > episodes[-1]
        torch.testing.assert_close(path.spawn_offset[:4], offsets[:4])
        assert not torch.equal(path.spawn_offset[-1], offsets[-1])
        assert path.lost_steps.count_nonzero() == 0
        assert extras["log"]["Episode_Metrics/target_lost_fraction"] == 1
        assert extras["log"]["Episode_Metrics/far_positive_reward_fraction"] == 0
        # Finish four routes on the next step, including a fall at the finish.
        from unittest.mock import patch
        from steadybot.training.mjlab_pipeline import scenario_runtime
        env.episode_length_buf[:4] = torch.ceil(path.end_time[:4] / env.step_dt).long()
        path.time_close[:4] = path.end_time[:4]
        from steadybot.training.mjlab_pipeline.follow_point import maneuver_route
        delta, _, _ = maneuver_route(path.end_time, path.maneuvers, path.recovery["burst_ramp_s"])
        wheels = env.scene["robot"].data.body_link_pos_w[:,path.wheels,:2].mean(1)
        path.origin[:4] = (wheels-delta)[:4]
        path.origin[1,0] += 1.
        original_condition = scenario_runtime.scenario_condition
        def condition(env, condition, **kwargs):
            value = original_condition(env, condition, **kwargs)
            if condition["operator"] == "fallen":
                value[2] = True
            return value
        with patch.object(scenario_runtime, "scenario_condition", side_effect=condition):
            _, rewards, dones, _ = wrapped.step(actions)
        assert dones[:3].all()
        assert env.last_episode_outcome[:3].tolist() == [1, 2, 4]
        assert env.outcome_counts[1] >= 1 and env.outcome_counts[3] == 1
        assert torch.all(env.reward_manager._step_reward[:2, env.reward_manager.active_terms.index("failure_termination")] == 0)
    finally:
        env.close()


def test_stand_reset_has_no_pursuit_metrics():
    from steadybot.training.mjlab_pipeline.registration import register_steadybot_tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    register_steadybot_tasks()
    cfg = load_env_cfg("Mjlab-Stand-Flat-SteadyBot")
    apply_scenario_program(cfg, load_scenario_program(Path("modes/stand/scenario.json")))
    cfg.scene.num_envs = 2
    assert not any("target_lost" in name or "far_positive" in name for name in cfg.metrics)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        wrapped = RslRlVecEnvWrapper(env)
        actions = torch.zeros((2, wrapped.num_actions), device=device)
        robot = env.scene["robot"]
        pose = robot.data.root_link_pose_w[1:2].clone()
        pose[:,3:] = torch.tensor([0.,1.,0.,0.], device=device)
        robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([1], device=device))
        env.episode_length_buf[:] = round(2/env.step_dt)
        _, _, dones, _ = wrapped.step(actions)
        assert dones.tolist() == [0, 1]
        assert env.last_episode_outcome.tolist() == [0, 4]
    finally:
        env.close()

def test_stationary_target_hold_and_independent_reset():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from steadybot.training.mjlab_pipeline.registration import register_steadybot_tasks
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    register_steadybot_tasks()
    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    apply_scenario_program(cfg, load_scenario_program(Path("modes/reach_point/scenario.json")))
    apply_overlay(cfg, agent, load_overlay(Path("modes/follow_point_v2/training.json")))
    cfg.scene.num_envs = 2
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        wrapped = RslRlVecEnvWrapper(env)
        path = env.pursuit
        initial = path.target.clone()
        env.episode_length_buf[:] = round(5 / env.step_dt)
        path.refresh(env)
        torch.testing.assert_close(path.target, initial)
        assert not path.velocity.any()
        assert ((path.distance >= 1.5) & (path.distance <= 8.)).all()
        assert path.limits["lost_distance_m"] > 8.
        wheels = env.scene["robot"].data.body_link_pos_w[:, path.wheels, :2].mean(1)
        path.origin[0] = wheels[0]
        path.stages.good.fill_(round(2 / env.step_dt) - 1)
        episodes = env.steadybot_episode_counters.clone()
        _, _, dones, _ = wrapped.step(torch.zeros((2, wrapped.num_actions), device=device))
        assert dones.tolist() == [1, 0]
        assert env.last_episode_outcome[0] == 1
        assert path.stages.good.tolist() == [0, 0]
        assert env.steadybot_episode_counters.tolist() == (episodes + dones).tolist()
        assert not torch.equal(path.target[0], initial[0])
        torch.testing.assert_close(path.target[1], initial[1])
    finally:
        env.close()
