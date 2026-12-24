from pathlib import Path
from types import SimpleNamespace

import mjlab.tasks
import pytest
import torch

from steadybot.training.mjlab_pipeline.actions import SteadyBotTorqueAction as Action, SteadyBotTorqueActionCfg
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
from steadybot.training.mjlab_pipeline.mit import check_mode, initialize, validate_profile


def profile():
    return load_overlay(Path("modes/stand_mit/training.json"))["actuator"]["mit_mode"]


def fixture(worlds=3, device="cpu"):
    cfg = SteadyBotTorqueActionCfg(entity_name="robot", mit_mode=profile(), delay_steps=1)
    def zeros(*shape):
        return torch.zeros(*shape, device=device)
    data = SimpleNamespace(joint_pos=zeros(worlds, 8), joint_vel=zeros(worlds, 8))
    ids = torch.arange(7, device=device)
    term = SimpleNamespace(
        cfg=cfg, device=device, num_envs=worlds, _target_ids=ids, _active_indices=ids,
        _active_limits=torch.tensor(cfg.torque_limits_nm[:7], device=device)[None],
        _speed_limits=torch.tensor(cfg.no_load_speed_rad_s, device=device)[None],
        _delay=zeros(4, worlds, 8), _delay_index=0,
        _raw_actions=zeros(worlds, 8), _applied_normalized=zeros(worlds, 8),
        delay_jitter_steps=torch.arange(worlds, device=device) % 3,
        _env=SimpleNamespace(physics_dt=.002),
        _entity=SimpleNamespace(data=data, set_joint_effort_target=lambda *a, **k: None))
    for name in ("_applied_torque", "_previous_target_sign", "_backlash_remaining", "_delivered_torque"):
        setattr(term, name, zeros(worlds, 7))
    for name in ("strength_scale", "battery_scale", "thermal_scale", "response_time_scale"):
        setattr(term, name, zeros(worlds, 1) + 1)
    term._push_command = lambda: Action._push_command(term)
    term._apply_reference = lambda: Action._apply_reference(term)
    initialize(term)
    return term


def test_delay_limits_and_feedback():
    t = fixture()
    t._raw_actions.fill_(1)
    for step in range(4):
        Action.apply_actions(t)
        assert (t.mit_diag[:, 0, 0] > 0).tolist() == [step > n for n in range(3)]
    torch.testing.assert_close(t.mit_diag[0, :4, 0].rad2deg(), torch.tensor([30., 100., 0., 10.]))
    assert t.mit_diag[0, 2, 2].item() == pytest.approx(4.8)
    assert t.mit_diag[0, 0, 3] == 1
    t._entity.data.joint_pos[:, 0] = t.mit_diag[:, 0, 0]
    t._entity.data.joint_vel[:, 0] = 1.
    Action.apply_actions(t)
    torch.testing.assert_close(t.mit_diag[:, 0, 2], torch.full((3,), -.4))
    t._entity.data.joint_vel[:, 1] = 50.
    t.mit_params[0, 4] = .01
    Action.apply_actions(t)
    assert t._applied_torque[:, 0].abs().max() <= .01
    assert t._applied_torque[:, 1].abs().max() == 0
    Action.reset(t, torch.tensor([1]))
    assert not t._delay[:, 1].any() and t._delay[:, 0].any()


def test_mode_isolation():
    cfg = profile()
    check_mode({}, None)
    saved = {"infos": {"control_mode": "mit_mode", "mit_mode": cfg}}
    check_mode(saved, cfg)
    with pytest.raises(ValueError):
        check_mode(saved, None)
    with pytest.raises(ValueError):
        check_mode({}, cfg)
    with pytest.raises(ValueError):
        validate_profile(dict(cfg, current_limit_a=-1))


@pytest.mark.parametrize("legacy", [False, True])
def test_restore_displaced_joint(legacy):
    t = fixture()
    if legacy:
        t.mit_params[0, 2] = 12.
    else:
        t.cfg.max_slew_nm_s = load_overlay(Path("modes/universal_c/jump_mix_training.json"))["actuator"]["max_slew_nm_s"]
    t._entity.data.joint_pos[:, 0] = .12
    for _ in range(1000):
        Action.apply_actions(t)
        # Synthetic load with joint-side inertia of 0.01 kg m².
        d = t._entity.data
        d.joint_vel[:, 0] += .002 * t._delivered_torque[:, 0] / .01
        d.joint_pos[:, 0] += .002 * d.joint_vel[:, 0]
    assert d.joint_pos[:, 0].abs().max() < .01


def test_mit_switch_for_every_registered_task():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from steadybot.entrypoints.train import _default_overlay
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay
    from steadybot.training.mjlab_pipeline.registry import STEADYBOT_TASKS

    for task in STEADYBOT_TASKS:
        path = _default_overlay(task)
        original = load_overlay(path)
        assert not original["actuator"].get("mit_mode")
        cfg = load_overlay(path, mit_mode=True)
        assert cfg["ppo"] == original["ppo"]
        env = load_env_cfg(task)
        apply_overlay(env, load_rl_cfg(task), cfg)
        assert env.actions["torque"].mit_mode == profile()
        assert env.events["actuator_parameters"].params["delay_jitter_steps"] == (0, 2)


@pytest.mark.parametrize("name", ["follow_point", "follow_point_v2", "follow_point_split",
                                  "follow_point_terrain", "reach_point", "reach_point_split",
                                  "reach_point_terrain"])
def test_mit_follow_scenarios(name, tmp_path):
    import json
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    env = load_env_cfg(task)
    root = Path("modes") / name
    cfg = load_overlay(root / "training_mit.json")
    program = load_scenario_program(root / "scenario.json")
    apply_scenario_program(env, program)
    agent = load_rl_cfg(task)
    apply_overlay(env, agent, cfg)
    assert env.actions["torque"].mit_mode == profile()
    assert agent.algorithm.class_name.endswith("ObjectivePPO") == name.endswith("_split")
    snapshot = tmp_path / "training.json"
    snapshot.write_text(json.dumps(cfg))
    assert load_overlay(snapshot) == cfg


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_jump_damping_is_local_and_restored_on_clearance(device):
    if device.startswith("cuda"):
        import warp as wp
        wp.init()
    t = fixture(5, device)
    t.dead_zone = torch.zeros((5, 1), device=device)
    t.cfg.push_kd = .25
    t._env.jump = SimpleNamespace(
        phase=torch.tensor([1., 2., 2., 3., 4.], device=device),
        air=torch.tensor([0., 0., .02, .04, 0.], device=device),
    )
    t._entity.data.joint_vel.fill_(1.)
    Action.process_actions(t, torch.zeros_like(t._raw_actions))
    Action.apply_actions(t)
    expected = torch.tensor([-.4, -.25, -.4, -.4, -.4], device=device)
    for i in (0, 1, 4, 5):
        torch.testing.assert_close(t.mit_diag[:, i, 2], expected)
    torch.testing.assert_close(t.mit_diag[:, 3, 2], torch.full_like(expected, -.25))
    Action.reset(t, torch.tensor([1], device=device))
    assert not t.mit_leg_kd.any()


def test_jump_speed_only_changes_leg_motors():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    cfg = load_env_cfg(task)
    root = Path("modes/jump_mit")
    apply_scenario_program(cfg, load_scenario_program(root / "scenario.json"))
    apply_overlay(cfg, load_rl_cfg(task), load_overlay(root / "training.json"))
    motor = cfg.actions["torque"]
    assert motor.no_load_speed_rad_s == (50, 50, 85, 12, 50, 50, 85)
    assert motor.push_kd == .25
    assert motor.mit_mode == profile()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_jump_push_gain_scales_legs_only_under_load(device):
    if device.startswith("cuda"):
        import warp as wp
        wp.init()
    t = fixture(5, device)
    t.dead_zone = torch.zeros((5, 1), device=device)
    t.cfg.push_kd = .25
    t._env.jump = SimpleNamespace(
        cfg={"min_push_gain": .65},
        phase=torch.tensor([1., 2., 2., 2., 2.], device=device),
        xyz=torch.tensor([[0., 0., z] for z in (.6, .6, .8, 1., .6)], device=device),
        air=torch.tensor([0., 0., 0., 0., .02], device=device),
    )
    t._entity.data.joint_pos.fill_(-.05)
    Action.process_actions(t, torch.zeros_like(t._raw_actions))
    Action.apply_actions(t)
    factors = torch.tensor([1., .72, .86, 1., 1.], device=device)
    for i in (0, 1, 4, 5):
        torch.testing.assert_close(t.mit_diag[:, i, 2], .05*t.mit_params[i, 2]*factors)
    torch.testing.assert_close(t.mit_diag[:, 3, 2], t.mit_diag[0, 3, 2].expand(5))
    Action.reset(t, torch.tensor([1], device=device))
    assert t.mit_push_gain[1] == 1


def test_mit_sweep_and_transfer():
    from copy import deepcopy
    from steadybot.training.mjlab_pipeline.mit import same_motor_hardware
    from steadybot.training.mjlab_pipeline.mit_eval import BASE, choose, grid

    profiles = grid()
    assert profiles[0] == BASE and len(set(profiles)) == 81
    old = profile()
    new = deepcopy(old)
    new["hip"]["kp"] += 3
    new["knee"]["kd"] += .1
    assert same_motor_hardware(old, new)
    new["wheel"]["kt_nm_a"] *= 1.1
    assert not same_motor_hardware(old, new)

    def report(idx, falls, holds):
        return dict(params=profiles[idx], starts="a", falls=falls, holds=holds,
                    peak_pitch=20, wheel_limit=.1)
    rows = [report(0, 40, 65), report(1, 21, 62), report(2, 30, 63)]
    assert choose(rows) is rows[2]
    rows[2]["starts"] = "b"
    with pytest.raises(ValueError):
        choose(rows)


def test_paired_hardware_only_on_full_eval_reset():
    from steadybot.training.mjlab_pipeline.mit_eval import pair_randomization
    mass = torch.zeros(256, 2)
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(body_mass=mass)),
                          num_envs=256, paired_trials=128)

    def randomize(env, env_ids):
        mass[env_ids] = env_ids.float()[:, None]

    randomize.model_fields = ("body_mass",)
    paired = pair_randomization(randomize)
    assert paired.model_fields == randomize.model_fields
    paired(env, torch.arange(256))
    torch.testing.assert_close(mass[128:], mass[:128])
    paired(env, torch.tensor([128]))
    assert mass[128, 0] == 128 and mass[0, 0] == 0
    env.paired_trials = 0
    paired(env, torch.arange(256))
    assert mass[255, 0] == 255


def test_paired_world_streams():
    from steadybot.training.mjlab_pipeline.world_rng import uniform_batch
    from steadybot.training.mjlab_pipeline.mit_eval import check_pairs
    env = SimpleNamespace(device="cpu", cfg=SimpleNamespace(seed=742), paired_trials=128)
    ids = torch.arange(384)
    args = (env, ids, torch.ones_like(ids), 42, -1., 1.)
    values = uniform_batch(*args, (5,))
    check_pairs(values, "reset")
    env.paired_trials = 0
    independent = uniform_batch(*args, (5,))
    torch.testing.assert_close(independent[:128], values[:128])
    with pytest.raises(ValueError):
        check_pairs(independent, "reset")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mit_sweep_kernel_matches_individual_pd_and_slew():
    import warp as wp
    from steadybot.training.mjlab_pipeline.mit_eval import BASE

    wp.init()
    def make():
        term = fixture(2, "cuda:0")
        term.cfg.wheel_velocity = {"limit_rad_s": 24., "kd": .45}
        term._active_indices = term._target_ids = torch.arange(8, device=term.device)
        for key in ("_active_limits", "_speed_limits", "_applied_torque", "_previous_target_sign",
                    "_backlash_remaining", "_delivered_torque"):
            tensor = getattr(term, key)
            setattr(term, key, torch.cat((tensor[:, :7], tensor[:, 3:4]), dim=1))
        initialize(term)
        term._raw_actions.fill_(.7)
        term._entity.data.joint_vel.fill_(.3)
        term.delay_jitter_steps.zero_()
        return term

    a, b = make(), make()
    rows = torch.tensor([BASE, (.65, 18., .6, 12., 40.)], device=a.device)
    a.mit_trials = wp.from_torch(rows)
    b.mit_params[[0, 1, 4, 5], 2:4] = rows[1, 1:3]
    b.mit_params[3::4, 2] = 12.
    b.mit_params[2::4, 3] = .65
    b.cfg.max_slew_nm_s = 40.
    for _ in range(5):
        Action.apply_actions(a)
        Action.apply_actions(b)
        torch.testing.assert_close(a.mit_diag[1], b.mit_diag[1])
        torch.testing.assert_close(a._delivered_torque[1], b._delivered_torque[1])
    assert not torch.equal(a._delivered_torque[0], a._delivered_torque[1])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_direct_wheel_drive(device):
    if device != "cpu":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        import warp as wp
        wp.init()
    t = pi_fixture(device)
    t.cfg.wheel_velocity = None
    t.cfg.wheel_torque = {"mode": "torque", "response_time_s": .015, "max_slew_nm_s": 100.}
    t._active_limits[:, 2::4] = 3.2
    initialize(t)
    t._raw_actions[:, 2] = .5
    t._raw_actions[:, 6] = -1.
    t._raw_actions[:, 7] = .2
    for speed in (0., 10., -10.):
        t._entity.data.joint_vel[:, 2::4] = speed
        Action.apply_actions(t)
        assert not t.wheel_pi.any()
        assert (t.mit_diag[:, 2::4, 1] == speed).all()
        assert t.mit_diag[0, 2, 2].item() == pytest.approx(1.6)
        assert t.mit_diag[0, 6, 2].item() == pytest.approx(-3.2)
        assert t.mit_diag[0, 7, 2] > 0


def pi_fixture(device="cpu", ki=3.0):
    t = fixture(2, device)
    t.cfg.delay_steps = 0
    t.cfg.wheel_velocity = {"limit_rad_s": 28., "kd": 1.1, "ki": ki}
    t._active_indices = t._target_ids = torch.arange(8, device=device)
    for name in ("_active_limits", "_speed_limits", "_applied_torque", "_previous_target_sign",
                 "_backlash_remaining", "_delivered_torque"):
        value = getattr(t, name)
        setattr(t, name, torch.cat([value[:, :7], value[:, 3:4]], dim=1))
    initialize(t)
    t.delay_jitter_steps.zero_()
    t.wheel_pi[:, :, 2] = 1.
    t._raw_actions[:, 2] = 1 / 28
    return t


def test_pi_anti_windup_contact_reversal_and_reset():
    t = pi_fixture()
    for _ in range(50):
        Action.apply_actions(t)
    assert t.wheel_pi[0, 0, 0] == pytest.approx(.3)
    assert t.wheel_pi[0, 1, 0] == 0
    t._raw_actions[:, 2] = .25
    Action.apply_actions(t)
    assert t.wheel_pi[0, 0, 0] <= .301
    t._raw_actions[:, 2] = -1 / 28
    Action.apply_actions(t)
    assert t.wheel_pi[0, 0, 0] == 0
    assert t._backlash_remaining[0, 2] > 0
    for _ in range(60):
        Action.apply_actions(t)
    assert t._delivered_torque[0, 2] < 0
    t.wheel_pi[0, 0, 2] = 0
    Action.apply_actions(t)
    assert t.wheel_pi[0, 0, 0] == 0
    assert t.wheel_pi[1, 0, 0] < 0
    Action.reset(t, [1])
    assert not t.wheel_pi[1, :, :3].any()
    assert (t.wheel_pi[:, :, 3] == 3.).all()


@pytest.mark.parametrize("ki", [0., 1., 3., 5.])
def test_wheel_speed_error_at_rest_and_zero_command(ki):
    t = pi_fixture(ki=ki)
    for _ in range(51):
        Action.apply_actions(t)
    assert t.mit_diag[0, 2, 2] == pytest.approx(1.1 + .1 * ki)
    t._raw_actions.zero_()
    Action.apply_actions(t)
    assert not t.wheel_pi[:, :, 0].any()
    assert not t.mit_diag[:, 2::4, 2].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pi_reference_matches_kernel():
    import warp as wp
    wp.init()
    a, b = pi_fixture(), pi_fixture("cuda:0")
    for cmd in (.04, .5, -.04, 0.):
        for t in (a, b):
            t._raw_actions[:, 2] = cmd
            for _ in range(25):
                Action.apply_actions(t)
        torch.testing.assert_close(a.wheel_pi, b.wheel_pi.cpu())
        torch.testing.assert_close(a.mit_diag, b.mit_diag.cpu())
        torch.testing.assert_close(a._delivered_torque, b._delivered_torque.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wheel_trial_matches_config_without_changing_legs():
    import warp as wp
    wp.init()
    cpu, gpu, sweep = pi_fixture(), pi_fixture("cuda:0"), pi_fixture("cuda:0")
    for term in (cpu, gpu):
        term.cfg.wheel_velocity.update(response_time_s=.005, max_slew_nm_s=200.)
    params = sweep.mit_params.cpu().tolist()
    rows = torch.tensor([[1.1, *params[0][2:4], params[3][2], 200., .005]] * 2, device=sweep.device)
    sweep.mit_trials = wp.from_torch(rows)
    for _ in range(10):
        for term in (cpu, gpu, sweep):
            term._raw_actions.fill_(.7)
            Action.apply_actions(term)
        for term in (gpu, sweep):
            torch.testing.assert_close(term._delivered_torque.cpu(), cpu._delivered_torque)


def test_sag_plateaus_at_rated_load():
    t = fixture()
    t._raw_actions[:, 1] = torch.tensor([.3, .7, 1.])
    t.delay_jitter_steps.zero_()
    for _ in range(200):
        Action.apply_actions(t)
    assert (t.mit_diag[:, 1, 2] > 4.).all()
    torch.testing.assert_close(t._applied_torque[:, 1], torch.full((3,), 4 * (1 - t.cfg.battery_sag_fraction)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_shaft_power_limits_survive_motor_lag(device):
    if device == "cuda":
        import warp as wp
        wp.init()
    t = fixture(device=device)
    t._raw_actions.fill_(1)
    t._speed_limits.fill_(100.)
    t._active_limits[:, 2::4] = 4.8
    t._applied_torque[:, 2::4] = 4.8
    speed = t._entity.data.joint_vel[:, :7]
    speed[:] = torch.tensor([25., -25., 40., -6., -25., 25., -40.], device=device)
    Action.apply_actions(t)
    power = (t._applied_torque * speed).abs()
    assert (power <= t.motor_power + 1e-4).all()
    torch.testing.assert_close(power[0, [2, 6]], torch.full((2,), 80., device=device))
