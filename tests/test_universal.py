from pathlib import Path
import torch
import pytest
from tensordict import TensorDict
from steadybot.training.mjlab_pipeline.universal_model import Universal, WIDTHS
from steadybot.training.mjlab_pipeline.universal import Curriculum, pack
from steadybot.training.mjlab_pipeline.jump import centered_spec
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay


def model():
    torch.manual_seed(42)
    cfg = load_overlay(Path("modes/universal_c/training.json"))
    return Universal(
        TensorDict(dict(actor=torch.zeros(1, 60)), [1]),
        {"actor": ["actor"]},
        "actor",
        8,
        hidden_dims=(128, 128),
        activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2},
        velocity_estimation=cfg["velocity_estimation"],
    )


def test_hardware():
    import mujoco as mj

    m = centered_spec(0.14, 0.2, True).compile()
    assert m.nu == 8 and m.neq == 0 and centered_spec(0.14, 0.2).compile().neq == 1
    assert sum(m.sensor_type == mj.mjtSensor.mjSENS_GYRO) == 5
    assert sum(m.sensor_type == mj.mjtSensor.mjSENS_ACCELEROMETER) == 5
    for side in ("left", "right"):
        assert m.joint(side + "_wheel_joint").axis.tolist() == [0.0, 1.0, 0.0]
    x = torch.arange(60.0).view(1, -1)
    out = pack(
        x[:, :30].view(1, 5, 6), x[:, 30:38], x[:, 38:46], x[:, 46:54], x[:, 54:57]
    )
    assert out.sort().values.tolist() == x[:, :57].tolist()
    assert sum(WIDTHS) == 60


def test_curriculum():
    c = Curriculum([15, 10, 10, 15, 15, 5, 10, 10, 10])
    assert c.mix()[0] == 100
    assert c.probe_due(480) and not c.probe_due(384)
    for _ in range(3):
        c.observe([100] + [0] * 14, [100] + [0] * 14)
    assert c.windows == 0 and c.updates == -1
    for hit in [109, 108, 109, 109, 110]:
        assert c.updates < 0
        c.observe_stand(hit, 128)
        c.observe([3] + [0] * 14, [100] + [0] * 14)
    assert c.updates == 0 and c.windows == 3
    assert c.rates[0] == .03 and c.stand_eval == 110 / 128
    c.updates = 200
    assert c.mix() == c.weights
    assert c.probe_due(2400) and not c.probe_due(480)
    c.observe_stand(89, 128)
    assert c.mix()[0] == pytest.approx(30)
    c.observe_stand(90, 128)
    assert c.mix() == c.weights
    with pytest.raises(ValueError):
        c.observe_stand(1, 1)


def test_stand_gate_resume():
    c = Curriculum([15, 10, 10, 15, 15, 5, 10, 10, 10])
    c.observe_stand(112, 128)
    other = Curriculum(c.weights)
    other.restore(vars(c), False)
    assert other.windows == 1 and other.stand_eval == 112 / 128
    legacy = dict(vars(c), recovery=True)
    del legacy["stand_eval"]
    other.restore(legacy, False)
    assert other.windows == 0 and not other.recovery and other.updates == -1


@torch.no_grad()
def test_ring_and_causality():
    a = model()
    a.pool["query"].normal_(std=.4)
    x = torch.randn(533, 2, 60)
    dones = torch.zeros(533, 2, 1, dtype=torch.bool)
    dones[37, 0] = True
    state = a.empty_state(x, 2)
    latent, _, _ = a.sequence(x, state[:-1], state[-1, :, 0], dones)
    expected = a.mlp(a.actor_features(latent))
    actual = []
    for i, step in enumerate(x):
        actual.append(a({"actor": step}))
        a.reset(dones[i])
    torch.testing.assert_close(torch.stack(actual), expected, rtol=0, atol=1e-5)
    b = model()
    b.load_state_dict(a.state_dict())
    b.reset(hidden_state=a.get_hidden_state())
    torch.testing.assert_close(
        a({"actor": x[0]}), b({"actor": x[0]}), atol=1e-5, rtol=0
    )


def test_gradient():
    a = model()
    x = torch.randn(9, 2, 60)
    s = a.empty_state(x, 2)
    latent, *_ = a.sequence(x, s[:-1], s[-1, :, 0], torch.zeros(9, 2, 1))
    a.mlp(a.actor_features(latent)).sum().backward(retain_graph=True)
    assert all(v.grad is None for v in a.velocity_head.parameters())
    a.zero_grad()
    a.velocity_prediction.sum().backward()
    assert all(b.qkv.weight.grad.abs().sum() > 0 for b in a.blocks)
    assert a.passes.grad.abs().sum(1).min() > 0


@pytest.mark.parametrize("scenario,training,limit", [
    ("scenario", "training", 4.8),
    ("reach_terrain", "terrain_training", 4.8),
    ("jump_mix", "jump_mix_training", 4.8),
])
def test_registered_profile(scenario, training, limit):
    from steadybot.training.mjlab_pipeline.registration import register_steadybot_tasks
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    register_steadybot_tasks()
    name = "Mjlab-FollowPoint-Flat-SteadyBot"
    env = load_env_cfg(name)
    agent = load_rl_cfg(name)
    apply_scenario_program(
        env, load_scenario_program(Path(f"modes/universal_c/{scenario}.json"))
    )
    apply_overlay(env, agent, load_overlay(Path(f"modes/universal_c/{training}.json")))
    from steadybot.training.mjlab_pipeline.mit import motor_rows
    torque = env.actions["torque"]
    model = env.scene.entities["robot"].spec_fn().compile()
    for index, side in ((2, "left"), (6, "right")):
        assert torque.torque_limits_nm[index] == limit
        assert motor_rows(torque.mit_mode)[index][4] == 9.0
        motor = model.actuator(side + "_wheel_motor")
        assert motor.ctrllimited[0]
        assert tuple(motor.ctrlrange) == (-limit, limit)
    assert list(env.observations["actor"].terms) == ["hardware", "travel_direction_xyz"]
    assert agent.actor.class_name.endswith(":Universal")
    assert len(env.actions["torque"].actuator_names) == 8
    assert env.actions["torque"].push_kd is None


def test_terrain_keeps_selected_leg_gains_and_slew_with_updated_wheel_kd():
    import csv
    from steadybot.training.mjlab_pipeline.mit import same_motor_hardware, wheel_kt_only
    from steadybot.training.mjlab_pipeline.mit_eval import choose

    with Path("docs/mit_2700.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 81
    reports = [
        dict(params=tuple(float(row[k]) for k in ("wheel_kd", "leg_kp", "leg_kd", "roll_kp", "slew_nm_s")),
             starts=128, falls=int(row["falls"]), holds=int(row["holds"]),
             peak_pitch=float(row["peak_pitch"]), wheel_limit=float(row["wheel_limit"]))
        for row in rows
    ]
    kd, leg, damping, roll, slew = choose(reports)["params"]
    assert kd == .65  # Historical sweep on model 2700.
    flat = load_overlay(Path("modes/universal_c/reach_flat_training.json"))
    terrain = load_overlay(Path("modes/universal_c/terrain_training.json"))
    assert terrain["ppo"] == {**flat["ppo"], "learning_rate": 8e-6}
    actuator = terrain["actuator"]
    assert actuator["max_slew_nm_s"] == 100
    mit = actuator["mit_mode"]
    assert flat["actuator"]["mit_mode"] == mit
    old = {**mit, "wheel": {"kt_nm_a": .11}}
    assert not same_motor_hardware(old, mit)
    assert not wheel_kt_only(old, mit)
    old = {**mit, "wheel": {"kt_nm_a": 0.24}}
    assert wheel_kt_only(old, mit)
    assert not wheel_kt_only(old, {**mit, "wheel": {"kt_nm_a": 0.45}})
    assert not wheel_kt_only(old, {**mit, "current_limit_a": 25})
    assert not wheel_kt_only({**old, "calibrated": True}, {**mit, "calibrated": True})
    for joint in ("hip", "knee"):
        assert (mit[joint]["kp"], mit[joint]["kd"]) == (16, .4)
    assert (mit["roll"]["kp"], mit["roll"]["kd"]) == (roll, .25)
    for name in ("reach_terrain", "jump_mix"):
        import json
        from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
        scenario = load_scenario_program(Path(f"modes/universal_c/{name}.json")).document
        assert scenario["jump"]["universal"]["wheel"] == {
            "mode": "torque",
            "max_slew_nm_s": 100., "response_time_s": .015,
        }
        assert scenario["jump"]["weights"]["speed_match"] == 6.0
        assert scenario["jump"]["universal"]["terrain_drive"]["uphill_speed"] == 8.0


@pytest.mark.parametrize("profile,kd", [(None, 0.16), ("reach_terrain", None), ("jump_mix", None)])
def test_wheel_speed_and_roll_feedback(profile, kd):
    from types import SimpleNamespace as NS
    from steadybot.training.mjlab_pipeline.mit import initialize, request
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    wheel = {"limit_rad_s": 18, "kd": kd}
    if profile:
        program = load_scenario_program(Path(f"modes/universal_c/{profile}.json"))
        wheel = program.document["jump"]["universal"]["wheel"]

    cfg = load_overlay(Path("modes/universal_c/training.json"))
    term = NS(
        num_envs=1,
        _target_ids=torch.arange(8),
        _active_limits=torch.ones(1, 8),
        cfg=NS(
            mit_mode=cfg["actuator"]["mit_mode"],
            push_kd=None,
            wheel_velocity=wheel if kd else None,
            wheel_torque=None if kd else wheel,
        ),
        _entity=NS(data=NS(joint_pos=torch.zeros(1, 8))),
    )
    initialize(term)
    command = torch.zeros(1, 8)
    command[0, 2::4] = 0.5
    command[0, 3::4] = torch.tensor([0.5, -0.5])
    velocity = torch.zeros_like(command)
    if kd is None:
        term._active_limits[:, 2::4] = 3.2
        command[0, 6] = -1.
        for speed in (-25., 0., 25.):
            effort = request(term, command, velocity.fill_(speed))
            torch.testing.assert_close(effort[0, 2::4], torch.tensor([1.6, -3.2]))
        assert not term.mit_params[2::4, 2:4].any()
        assert not term.wheel_pi.any()
        effort = request(term, command, velocity.zero_())
        assert effort[0, 3] > 0 and effort[0, 7] < 0
        from steadybot.training.mjlab_pipeline.exporter import _with_mit_output
        info = dict(mit_mode=term.cfg.mit_mode, actuator_config=dict(
            wheel_torque=wheel, dead_zone=0., torque_limits_nm=term._active_limits[0].tolist()))
        mixed, units = _with_mit_output(torch.nn.Identity(), info)
        assert units == "joint_position_rad_wheel_torque_nm"
        torch.testing.assert_close(mixed(command)[0, 2::4], effort[0, 2::4])
        assert mixed(command)[0, 7] < 0
        return
    velocity[0, 2::4] = .5 * wheel["limit_rad_s"] + torch.tensor([-1., 1.])
    effort = request(term, command, velocity)
    torch.testing.assert_close(effort[0, 2::4], torch.tensor([kd, -kd]))
    assert effort[0, 3] > 0 and effort[0, 7] < 0
    assert (term.mit_params[2::4, 2] == 0).all()
    # Both wheels must reach the same speed limit in reverse and forward.
    command[0, 2::4] = torch.tensor([-1., 1.])
    request(term, command, torch.zeros_like(command))
    expected = torch.tensor([-1., 1.]) * wheel["limit_rad_s"]
    torch.testing.assert_close(term.mit_diag[0, 2::4, 0], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA QAT parity")
def test_unchanged_policy_replay():
    from steadybot.training.mjlab_pipeline.precision import configure_precision

    a = model().cuda()
    a.cache_backend = "graph"
    configure_precision(a, "bf16", "int8", "int8")
    obs = torch.randn(96, 32, 60, device="cuda")
    done = torch.rand(96, 32, 1, device="cuda") < 0.03
    actions = []
    with torch.inference_mode():
        for i, x in enumerate(obs):
            actions.append(a({"actor": x}))
            a.reset(done[i])
    state = a.empty_state(obs, 32)
    z = a.sequence(obs, state[:-1], state[-1, :, 0], done)[0]
    scored = a.mlp(a.actor_features(z))
    kl = ((scored - torch.stack(actions)).square().sum(-1) / (0.15**2 * 2)).mean()
    assert kl.item() < 0.001
    scored.square().mean().backward()
    assert a.blocks[1].out.weight.grad.abs().sum() > 0


def test_reward_panels_are_independent_of_ppo_objectives():
    from steadybot.training.mjlab_pipeline.jump import reward_keys
    from steadybot.training.mjlab_pipeline.live_viewer import objective_columns

    terms = list(reward_keys({"mix": {}}))
    session = {"fields": {"hardware": {}}, "reward_terms": terms, "ppo_objectives": {}}
    panels = objective_columns(session, None)
    assert sorted(i for cols in panels.values() for i in cols) == list(
        range(len(terms))
    )
    assert not session["ppo_objectives"]


def test_stand_recovery():
    import json
    from steadybot.training.mjlab_pipeline.jump import balance_recovery, reward_keys

    jump = json.loads(Path("modes/universal_c/scenario.json").read_text())["jump"]
    cfg = jump["universal"]["recovery"]
    assert reward_keys(jump)[-2:] == ("recovery", "failure")

    def step(p=.1, v=.4, old=.12, rate=.6, torque=.2, valid=True, ground=True):
        return balance_recovery(cfg, *map(torch.tensor, (
            p, v, old, rate, torque, valid, ground)), .02)

    reward, drift = step()
    assert reward > 0 and 0 < drift < 1
    assert step(-.1, -.4, -.12, -.6, -.2) == (reward, drift)
    assert step(torque=0)[0] < reward
    assert step(p=.12, v=.6)[0] == 0
    assert step(p=.12, v=.6, old=.1, rate=.4)[0] + reward <= 1e-5
    assert step(ground=False) == (0, 1)
    assert step(valid=False) == (0, 1)
    assert step(0., 0., 0., 0.) == (0, 1)


@torch.no_grad()
def test_attention_heads_and_replay():
    import numpy as np
    from steadybot.training.mjlab_pipeline.live_bridge import attention_snapshot
    from steadybot.training.mjlab_pipeline.universal_view import attention_panel, entropy_bits

    actor = model()
    actor.diagnostics = True
    x = torch.randn(4, 3, 60)
    for step in x:
        actor({"actor": step})
    ids = torch.tensor([2, 0])
    empty = attention_snapshot(None, ids, x)
    snapshot = attention_snapshot(actor.attention, ids, x)
    assert {k: v.shape for k, v in snapshot.items()} == {k: v.shape for k, v in empty.items()}
    for n, k in enumerate((0, 2)):
        torch.testing.assert_close(snapshot["spatial"][:, n], actor.attention[k][ids])
    torch.testing.assert_close(snapshot["local_heads"], actor.attention[1][ids].mean(1))
    for k in range(4):
        row = actor.attention[k + 3][ids].mean((1, 2))
        torch.testing.assert_close(snapshot["temporal"][:, k+1, :row.shape[-1]], row)
    frame = {k: v.numpy() for k, v in snapshot.items()}
    frame["env_ids"] = ids.numpy()
    assert entropy_bits(np.ones(8)/8) == pytest.approx(3)
    assert entropy_bits(np.eye(8)).tolist() == [0] * 8
    for head in range(1, 5):
        panel = attention_panel(frame, 0, head)
        assert f"Env 2 · Head {head}" in panel and "Wheels reads Body IMU" in panel
        assert f"H{head} ·" in panel and panel.count("×") == 1
        for n in (0, 1):
            assert f"{frame['spatial'][0,n,head-1,5,0]:.2%}" in panel
    mean = attention_panel(frame, 1)
    assert mean.count("×") == 4
    frame.pop("local_heads")
    frame["spatial"] = frame["spatial"].mean(axis=2)
    assert mean == attention_panel(frame, 1)
    assert "Only mean" in attention_panel(frame, 0, 1)


def test_frozen_attention_switches_heads_without_changing_world():
    from types import SimpleNamespace
    import numpy as np
    from steadybot.training.mjlab_pipeline.live_viewer import ViserLiveViewer
    from steadybot.training.mjlab_pipeline.universal_view import HEADS

    viewer = ViserLiveViewer.__new__(ViserLiveViewer)
    viewer._attention_sample = None
    viewer.attention_head = SimpleNamespace(options=HEADS, value=HEADS[0])
    viewer.freeze_attention = SimpleNamespace(value=False)
    viewer.attention_html = SimpleNamespace(content="")
    frame = dict(env_ids=np.array([123, 456]), spatial=np.full((2, 2, 4, 8, 8), 0.125),
                 temporal=np.zeros((2, 5, 21)), local_heads=np.zeros((2, 4, 17)))
    frame["spatial"][1, :, 3] = np.eye(8)
    viewer._show_attention(frame, 1)
    viewer.freeze_attention.value = True
    viewer.attention_head.value = HEADS[4]
    frame["spatial"][:] = .125
    viewer._show_attention(frame, 0)
    assert "Env 456 · Head 4" in viewer.attention_html.content
    assert "100.00%" in viewer.attention_html.content
    viewer.freeze_attention.value = False
    viewer._show_attention(frame, 0)
    assert "Env 123 · Head 4" in viewer.attention_html.content
    assert "3.000 / 3 bits" in viewer.attention_html.content


def test_stand_probe_snapshot_does_not_replace_latest(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.runner import SteadyBotOnPolicyRunner

    runner = SteadyBotOnPolicyRunner.__new__(SteadyBotOnPolicyRunner)
    runner._steadybot_training_env = SimpleNamespace(unwrapped=SimpleNamespace())
    runner.jump = {"universal": True}
    runner.terrain = False
    runner.current_learning_iteration = 500
    monkeypatch.setattr(runner, "_save_snapshot",
                        lambda path, infos=None: Path(path).write_bytes(b"weights"))
    runner.save(str(tmp_path / "model_500.pt"))
    assert (tmp_path / "latest.pt").read_bytes() == b"weights"
    (tmp_path / "latest.pt").write_bytes(b"previous")
    runner._save_snapshot(str(tmp_path / "probe.pt"))
    assert (tmp_path / "latest.pt").read_bytes() == b"previous"


def test_jump_follow_from_stand_only():
    from steadybot.training.mjlab_pipeline.jump_mix import sample_task
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/jump_follow.json")).document["jump"]
    weights = cfg["mix"]["percent"]
    focus = Curriculum(weights, cfg["universal"]["focus"])
    previous = Curriculum([15, 10, 10, 15, 15, 5, 10, 10, 10])
    previous.observe_stand(85, 128)
    focus.restore(vars(previous), False)
    assert focus.updates == 0 and not focus.probe_due(2400)
    assert focus.mix() == weights
    sample = torch.full((100, 4), 0.5)
    sample[:, 0] = (torch.arange(100) + .5) / 100
    tasks, cmd = sample_task(sample, focus.mix(), focus.level, full_range=True)
    assert tasks.bincount(minlength=9).tolist() == weights
    assert (cmd[tasks != 8, 2] > .5).all()
    assert (cmd[tasks == 8, 2] == .2).all()
    assert (cmd[tasks == 4, :2] == 0).all()
    assert (cmd[tasks == 5, :2].norm(dim=1) > 0).all()
    ordinary, _ = sample_task(sample, focus.mix(), focus.level, ordinary=True)
    assert set(ordinary.tolist()) == {4, 5}
    focus.updates = 345
    focus.restore(vars(focus), False)
    assert focus.updates == 345 and focus.mix() == weights


def test_reach_flat_only():
    from types import SimpleNamespace
    import numpy as np
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH, sample_task
    from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program

    program = load_scenario_program(Path("modes/universal_c/reach_flat.json"))
    cfg = program.document["jump"]
    model = compile_scene_spec(program).compile()
    assert model.nhfield == 1 and np.all(model.hfield_data == 0)
    assert cfg["universal"]["push_n"] == 0 and cfg["mix"]["radius_m"] == .25
    c = Curriculum(cfg["mix"]["percent"], cfg["universal"]["focus"])
    c.restore(vars(Curriculum([15, 10, 10, 15, 15, 5, 10, 10, 10])), False)
    sample = torch.rand(128, 4)
    task, xyz = sample_task(sample, c.mix(), c.level)
    assert (task == REACH).all() and (xyz[:, 2] == .2).all()
    j = SimpleNamespace(cfg=cfg, task=task, age=torch.zeros(128), xyz=xyz, ticks=task)
    mix = Exercises(j)
    assert not mix.schedule(j, torch.ones_like(task), sample).any()


def test_reach_course_progress_and_resume():
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    cfg = load_scenario_program(Path("modes/universal_c/reach_flat.json")).document["jump"]
    course = cfg["universal"]["reach_course"]
    training = load_overlay(Path("modes/universal_c/reach_flat_training.json"))
    assert training["ppo"]["learning_rate"] == 5e-6
    assert cfg["universal"]["wheel"]["kd"] == .35
    assert cfg["weights"]["speed_match"] == 3.25
    assert course["levels"][3] == [1.5, 15, 180]
    direct = Curriculum(cfg["mix"]["percent"], "reach_flat", course)
    assert direct.reach_level == 3
    previous = Curriculum(direct.weights, "reach_flat")
    previous.reach_level, previous.reach_rate, previous.reach_mastery = 1, .6, .9
    direct.restore(vars(previous), False)
    assert direct.reach_level == 3 and direct.reach_rate == -1 and direct.reach_mastery == .9
    c = Curriculum(cfg["mix"]["percent"], "reach_flat")
    assert c.stand_eval == -1.0
    assert not c.observe_reach(course, 127, 127, 127)
    c.observe_reach(course, 128, 64, 128)
    assert c.reach_level == 0 and c.reach_mastery == .25
    c.observe_reach(course, 128, 63, 128)
    assert c.reach_streak == 0
    for level in range(1, 5):
        c.observe_reach(course, 128, 64, 128)
        c.observe_reach(course, 128, 64, 128)
        assert c.reach_level == min(level, 3)
    restored = Curriculum(c.weights, "reach_flat")
    restored.restore(vars(c), False)
    assert restored.reach_level == 3 and restored.reach_mastery == c.reach_mastery


def test_reach_full_circle_has_uniform_relative_bearings():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline import jump_mix as jm
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    cfg = load_scenario_program(Path("modes/universal_c/reach_flat.json")).document["jump"]
    skills = Curriculum(cfg["mix"]["percent"], "reach_flat", cfg["universal"]["reach_course"])
    n = 16384
    ids = torch.arange(n)
    zeros = torch.zeros(n)
    j = SimpleNamespace(cfg=cfg, task=torch.full_like(ids, jm.REACH), skills=skills,
                        age=zeros, ticks=ids, xyz=torch.zeros(n, 3), commanded=torch.zeros(n, 3))
    env = SimpleNamespace(scene={}, cfg=SimpleNamespace(seed=42), device="cpu",
                          steadybot_episode_counters=torch.ones_like(ids),
                          steadybot_episode_start_root_pos=torch.zeros(n, 3))
    mix = jm.Exercises(j)
    half = torch.linspace(-torch.pi / 2, torch.pi / 2, n)
    mix.reset(j, env, ids, torch.stack([half.cos(), zeros, zeros, half.sin()], 1))
    angle = torch.atan2(j.commanded[:, 1], j.commanded[:, 0])
    counts = torch.histc(angle, bins=8, min=-torch.pi, max=torch.pi)
    assert ((counts - n / 8).abs() < 0.1 * n / 8).all()
    assert 1.5 <= mix.distance.min() < 1.55 and 14.95 < mix.distance.max() <= 15


def test_reach_relative_spawn_and_turn(monkeypatch):
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline import jump_mix as jm
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    cfg = load_scenario_program(Path("modes/universal_c/reach_flat.json")).document["jump"]
    c = Curriculum(cfg["mix"]["percent"], "reach_flat")
    z = torch.zeros(2)
    ids = torch.arange(2)
    no = z.bool()
    j = SimpleNamespace(cfg=cfg, ticks=ids, skills=c, age=z, task=ids*0+jm.REACH,
                        xyz=torch.zeros(2,3), commanded=torch.zeros(2,3),
                        w=cfg["weights"], xy_speed=z, quiet=~no, yaw_rate=z, vz=z, support=torch.ones(len(z), 2, dtype=torch.bool), tilt_cosine=z+1)
    env = SimpleNamespace(scene={}, steadybot_episode_counters=ids,
                          steadybot_episode_start_root_pos=torch.zeros(2,3))
    monkeypatch.setattr(jm, "uniform_batch", lambda *args: ids[:,None].float().expand(2,12))
    m = jm.Exercises(j)
    for k, (low, high, angle) in enumerate(m.course["levels"]):
        c.reach_level = k
        m.reset(j, env, ids, torch.tensor([[0.,0.,0.,1.]]*2))
        torch.testing.assert_close(m.distance, torch.tensor([low,high]).float())
        actual = torch.atan2(j.commanded[:,1], j.commanded[:,0]).rad2deg().abs()
        expected = min(angle, 360 - angle)
        torch.testing.assert_close(actual, torch.full_like(z, expected), atol=.001, rtol=0.)
        torch.testing.assert_close(m.best_bearing.rad2deg(), actual, atol=.001, rtol=0.)
    m.end = z + 45
    m.heading_error = z + 80
    first = m.targets(j,.02,no,~no,z)
    m.heading_error = z + 85
    m.targets(j,.02,no,~no,z)
    m.heading_error = z + 80
    again = m.targets(j,.02,no,~no,z)
    assert (first > again).all()
    j.xy_speed = torch.full_like(z, .20)
    j.quiet = m.quiet_motion(j.xy_speed, torch.tensor([.40, -.40]))
    assert j.quiet.all()
    assert not m.quiet_motion(torch.tensor([.201, .20]), torch.tensor([.40, -.401])).any()
    m.distance.fill_(.251)
    m.targets(j,.02,no,~no,z)
    assert not m.hold.any()
    m.distance.fill_(.25)
    m.hold.fill_(1.98)
    m.targets(j,.02,no,~no,z)
    assert m.last_success.all()
    assert m.course_counts.tolist() == [2,2,2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Universal C CUDA replay")
@pytest.mark.parametrize("st", ["0", "1"])
def test_fused_ppo_and_ring_equivalence(monkeypatch, st):
    monkeypatch.setenv("STEADYBOT_UC_ST", st)
    pytest.importorskip("triton")
    from steadybot.training.mjlab_pipeline.precision import configure_precision

    torch.manual_seed(42)
    obs = torch.randn(96, 32, 60, device="cuda")
    resets = torch.rand(96, 32, 1, device="cuda") < .03
    context = torch.randn(529, 32, 64, device="cuda", dtype=torch.float16)
    context[-1, :, 0] = torch.arange(32, device="cuda") * 17
    outputs = []
    for fused in ("0", "1"):
        monkeypatch.setenv("STEADYBOT_UC_FUSED", fused)
        actor = model().cuda()
        configure_precision(actor, "bf16", "int8", "int8")
        actor.cache_backend = "graph"
        z, _, _ = actor.sequence(obs, context[:-1], context[-1, :, 0], resets, return_state=False)
        actions = actor.mlp(actor.actor_features(z))
        (actions.square().mean() + actor.velocity_prediction.square().mean() * .1).backward()
        grads = torch.cat([p.grad.flatten() for p in actor.parameters() if p.grad is not None])
        with torch.inference_mode():
            roll = []
            for t in range(140):
                roll.append(actor({"actor": obs[t % 96]}).clone())
                actor.reset(resets[t % 96])
        outputs.append((actions.detach(), torch.stack(roll), grads))
    for ref, actual in zip(outputs[0][:2], outputs[1][:2]):
        torch.testing.assert_close(ref, actual, rtol=0, atol=0)
    ref, actual = outputs[0][2], outputs[1][2]
    assert (ref - actual).norm() < ref.norm() * 5e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton window gradients")
@pytest.mark.parametrize("stride,count,heads", [(1,16,4),(1,8,1),(1,16,1),(4,16,1),(8,16,1)])
def test_fused_temporal_gradients(stride, count, heads):
    pytest.importorskip("triton")
    from steadybot.training.mjlab_pipeline.universal_model import Window

    torch.manual_seed(42)
    summary = heads == 1
    window = Window(stride,count,summary).cuda()
    past = 128 if summary else 16
    q = torch.randn(11,7,8,heads,4,device="cuda",requires_grad=True)
    age = torch.randint(0,129,(11,7),device="cuda")
    h = torch.randn(past+11,7,8,8,device="cuda",requires_grad=True)
    s = torch.randn(11,7,8,4,8,device="cuda",requires_grad=True) if summary else None
    dy = torch.randn_like(q)
    def run(fused):
        window.fused = fused
        out, weights = window(q,h,age,past,s)
        return out, weights, torch.autograd.grad(out,(q,h,s) if summary else (q,h),dy)
    y,w,grads = run(False)
    z,a,fast = run(True)
    torch.testing.assert_close(z,y,atol=0,rtol=0)
    torch.testing.assert_close(a,w,atol=0,rtol=0)
    for left,right in zip(grads,fast):
        torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Packed temporal attention")
@pytest.mark.parametrize("heads,length", [(4, 17), (1, 13), (1, 21)])
def test_packed_temporal_scores(heads, length):
    pytest.importorskip("triton")
    from steadybot.training.mjlab_pipeline.universal_cuda import _weights

    torch.manual_seed(42)
    # Use the actual QKV row stride and a nonzero offset for single-head views.
    raw = torch.randn(96, 32, 8, 24, device="cuda")
    q = raw[..., :16].unflatten(-1, (4, 4))[..., -heads:, :]
    k = torch.randn(96, 32, 8, length, 4, device="cuda")
    valid = torch.rand(96, 32, length, device="cuda") > 0.3
    valid[..., 0] = True
    logits = q @ k.transpose(-2, -1) * 0.5
    ref = logits.masked_fill(~valid[:, :, None, None, :], -1e9).softmax(-1)
    torch.testing.assert_close(_weights(q, k, valid), ref, atol=0, rtol=0)


def test_mountain_reach_then_mixed_jumps():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline import terrain
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH, sample_task
    from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program

    program = load_scenario_program(Path("modes/universal_c/reach_terrain.json"))
    cfg = program.document["jump"]
    spec = compile_scene_spec(program)
    # Match the entity prefix added by the MJLab scene.
    spec.geoms[0].name = "task_objects/dsl_jump_floor"
    model = spec.compile()
    assert cfg["mix"]["radius_m"] == .35
    assert model.hfield_size[0, 2] > 1
    n = 1024
    ids = torch.arange(n)
    env = SimpleNamespace(
        num_envs=n, device="cpu", cfg=SimpleNamespace(seed=42, auto_reset=True),
        steadybot_episode_counters=ids * 0, steadybot_scenario_program=program.document,
        sim=SimpleNamespace(mj_model=model, model=SimpleNamespace(
            geom_friction=torch.ones(n, model.ngeom, 3))),
    )
    xyz = torch.zeros(n, 3)
    terrain.spawn(env, ids, xyz)
    assert (env.land_region == 2).all() and (xyz[:, :2] > 16).all()
    assert xyz[:, 2].std() > .1
    skills = Curriculum(cfg["mix"]["percent"], "reach_terrain", cfg["universal"]["reach_course"])
    sample = torch.rand(n, 4)
    task, cmd = sample_task(sample, skills.mix(), skills.level)
    assert (task == REACH).all() and (cmd[:, 2] == .2).all()
    j = SimpleNamespace(cfg=cfg, task=task, age=torch.zeros(n), xyz=cmd, ticks=task)
    assert not Exercises(j).schedule(j, torch.ones_like(task), sample).any()
    skills.updates = 2450
    mixed = load_scenario_program(Path("modes/universal_c/jump_mix.json"))
    env.steadybot_scenario_program = mixed.document
    terrain.spawn(env, ids, xyz.zero_())
    assert set(env.land_region.tolist()) == {0, 2}
    cfg = mixed.document["jump"]
    c = Curriculum(cfg["mix"]["percent"], cfg["universal"]["focus"])
    c.restore(vars(skills), False)
    assert c.updates == 0
    assert c.mix() == [5, 6, 5, 5, 42, 18, 5, 7, 7]
    c.updates = 150
    c.restore(vars(c), False)
    assert c.updates == 150
    sample = torch.zeros(100, 4)
    sample[:, 0] = (torch.arange(100) + .5) / 100
    tasks, commands = sample_task(sample, c.mix(), c.level)
    assert tasks.bincount().tolist() == c.mix()
    assert (commands[:, 2] > .5).sum() == 60


def test_mixed_reach_radius_tracks_surface_and_partial_resets():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH, FOLLOW
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    ids = torch.arange(3)
    z = torch.zeros(3)
    j = SimpleNamespace(cfg=cfg, task=torch.tensor([REACH, REACH, FOLLOW]),
                        age=z, xyz=torch.zeros(3, 3), ticks=ids, quiet=z.bool().logical_not(),
                        xy_speed=z, w=cfg["weights"], yaw_rate=z, vz=z, support=torch.ones(len(z), 2, dtype=torch.bool), tilt_cosine=z+1)
    env = SimpleNamespace(land_region=torch.tensor([0, 2, 2]), device="cpu",
                          cfg=SimpleNamespace(seed=42), steadybot_episode_counters=ids)
    m = Exercises(j)
    m.reset(j, env, ids)
    torch.testing.assert_close(m.radius, torch.tensor([.25, .35, .25]))
    m.distance.fill_(.30)
    cmd = m.target_command(torch.stack((m.distance, z), 1), m.distance, z, j.task == REACH)
    assert cmd[0, 0] > 0 and cmd[1, 0] == 0
    m.end = z + 45
    m.hold.fill_(1.98)
    m.targets(j, .02, z.bool(), j.quiet, z)
    assert m.last_success[:2].tolist() == [False, True]
    env.land_region[1] = 0
    m.reset(j, env, ids[1:2])
    torch.testing.assert_close(m.radius, torch.full_like(z, .25))


def test_reach_hold_quality_and_single_interruption():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH, FOLLOW
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    z = torch.zeros(9)
    no = z.bool()
    j = SimpleNamespace(cfg=cfg, age=z, ticks=z.long(), xyz=torch.zeros(9, 3),
                        task=torch.full((9,), REACH), w=cfg["weights"], xy_speed=z.clone(),
                        yaw_rate=z.clone(), vz=z.clone(), support=torch.ones(len(z), 2, dtype=torch.bool), tilt_cosine=z+1, quiet=~no)
    m = Exercises(j)
    m.end = z + 45
    m.goal_task.fill_(True)
    m.distance[1] = .125
    j.xy_speed[2] = .10
    j.yaw_rate[3] = -.20
    j.vz[4] = -.09
    j.tilt_cosine[5] = .97
    m.distance[6] = .26
    j.task[7] = FOLLOW
    settled = ~no
    settled[8] = False
    m.entered.fill_(1)
    m.targets(j, .02, no, settled, z)
    torch.testing.assert_close(m.hold_bonus, torch.tensor([5.020] + [4.720]*5 + [0.]*3))
    assert not m.reset_cost.any()
    m.hold[:6] = 1.
    j.quiet[0] = False
    settled[1] = False
    m.distance[2] = .26
    m.hold[3] = 1.98
    fall = no.clone()
    fall[4] = True
    j.support[1, 0] = False
    j.yaw_rate[0] = .41
    m.hold_gap[:2] = .10
    first = m.targets(j, .02, fall, settled, z)
    assert m.last_success[3]
    torch.testing.assert_close(m.reset_cost, torch.tensor([1.6]*3 + [0.]*6))
    second = m.targets(j, .02, fall, settled, z)
    assert not m.reset_cost.any()
    assert ((second[0] - first[0]) * .02).item() == pytest.approx(1.6)
    # The streak penalty is one-shot. Excess yaw still incurs a continuous cost.
    assert m.brake_cost[0].item() == pytest.approx(.009, abs=1e-7)
    assert (second[0] + m.brake_cost[0]).item() == pytest.approx(
        cfg["weights"]["zone"] + .1 * cfg["universal"]["brake"])
    assert ((second[2] - first[2]) * .02).item() == pytest.approx(1.6 + cfg["weights"]["exit"])


def test_slope_penalty_keeps_the_body_horizontal():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    from steadybot.training.mjlab_pipeline.terrain import N, STEP
    from steadybot.training.mjlab_pipeline.universal import slope_cosine, slope_level_cost

    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]["universal"]["slope_alignment"]
    offsets = torch.tensor([[1., 0], [0, 1], [-1, 0], [0, -1]]) * cfg["probe_m"]
    angle = torch.deg2rad(torch.tensor(30.))
    plane = (torch.arange(N) - N // 2) * STEP * angle.tan()
    origins = torch.tensor([[0., 0, 0], [10., -7, 0], [-4., 4, 0]])
    env = SimpleNamespace(ground_grid=plane.repeat(N), scene=SimpleNamespace(env_origins=origins))
    slope = slope_cosine(env, origins[:, :2], offsets)
    torch.testing.assert_close(slope, angle.cos().expand(3), atol=2e-5, rtol=0)
    enabled = torch.ones(3, dtype=torch.bool)
    # A horizontal chassis is best even on a 30-degree incline.
    tilt = torch.deg2rad(torch.tensor([0., 10., 30.])).cos()
    cost = slope_level_cost(tilt, slope, enabled, cfg)
    assert 0 == cost[0] < cost[1] < cost[2] == cfg["cap"]
    assert not slope_level_cost(tilt, slope, ~enabled, cfg).any()
    assert not slope_level_cost(tilt, torch.ones_like(slope), enabled, cfg).any()
    assert not slope_level_cost(torch.full_like(tilt, .999), slope, enabled, cfg).any()
    grades = torch.deg2rad(torch.tensor([5., 10., 30.])).cos()
    costs = slope_level_cost(tilt[1].expand(3), grades, enabled, cfg)
    assert 0 < costs[0] < costs[1] == costs[2]


def test_forward_pitch_guard_distinguishes_growth_from_recovery():
    from steadybot.training.mjlab_pipeline.jump import forward_pitch_guard
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]["universal"]["forward_pitch"]
    angles = torch.deg2rad(torch.tensor([-25., 3., 10., 10., 10., 16., 45., 45.]))
    zero = torch.zeros_like(angles)
    gravity = torch.stack((angles.sin(), zero, -angles.cos()), 1)
    omega = torch.zeros_like(gravity)
    omega[:, 1] = torch.tensor([0., 2., -1., 0., 1., 0., -3., 1.])
    cost, credit = forward_pitch_guard(gravity, omega, torch.arange(8) != 7, cfg)
    torch.testing.assert_close(cost[[1, 7]], torch.zeros(2), atol=1e-7, rtol=0)
    assert credit[1] == credit[7] == 1
    assert cost[0] == cost[5] and credit[0] == 0
    gravity[:, 0].neg_()
    mirrored = forward_pitch_guard(gravity, -omega, torch.arange(8) != 7, cfg)
    torch.testing.assert_close(mirrored[0], cost)
    torch.testing.assert_close(mirrored[1], credit)
    assert 0 < cost[2] == cost[3] < cost[4] < cost[5] == cost[6] == 5.625
    assert 1 > credit[2] == credit[3] > credit[4] > credit[5] == credit[6] == 0


def test_axle_catch_requires_real_recovery():
    from steadybot.training.mjlab_pipeline.jump import axle_recovery
    cfg = dict(center_weight=2., growth_cost=1.5, accel_scale=40.)
    def score(x, v, rate=0., support=True, valid=True):
        return axle_recovery(cfg, torch.tensor(x), torch.tensor(-.05), torch.tensor(v),
                             torch.tensor(0.), torch.tensor(-.2), torch.tensor(rate),
                             torch.tensor(support), torch.tensor(valid), .02)
    assert score(-.04, -1.) > score(-.04, 1.) > 0
    assert score(-.05, -1.) == score(-.04, -1., support=False) == 0
    assert score(-.05, -1., -1.) < 0
    assert score(-.06, -1.) < 0 and score(-.06, -1., valid=False) == 0


def test_ground_recovery():
    from steadybot.training.mjlab_pipeline.jump import ground_motion, moving_recovery
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]["universal"]
    valid = ground_motion(torch.arange(9), torch.ones(9, dtype=torch.bool))
    assert valid.nonzero().flatten().tolist() == [3, 6, 7, 8]
    assert not ground_motion(torch.arange(9), torch.zeros_like(valid)).any()
    # Restoring at constant angle with decreasing forward angular velocity.
    angle = torch.full((5,), .15)
    rate = torch.ones(5)
    torque = torch.tensor([1., -1., 1., 1., 1.])
    enabled = torch.tensor([True, True, True, False, True])
    both = torch.tensor([True, True, False, True, True])
    recover, correcting = moving_recovery(cfg["recovery"], angle, rate*0, angle, rate,
                                            torque, enabled, both, .02)
    worsen, _ = moving_recovery(cfg["recovery"], angle, rate, angle, rate*0,
                                 torque, enabled, both, .02)
    assert recover[0] > recover[1] > 0
    assert recover[2] == recover[3] == 0
    assert (recover + worsen <= 0).all()
    assert correcting.tolist() == [True, False, False, False, True]


def test_recovery_viewer():
    from steadybot.training.mjlab_pipeline.live_viewer import _motion_recovery
    import numpy as np
    assert not _motion_recovery({}, 0)
    diag = np.zeros((1, 8, 4))
    diag[0, 2, 0] = 12.
    html = _motion_recovery(dict(mit_diag=diag, pitch_guard=np.zeros((1, 3)),
                            motion_recovery=np.array([[.2, .01, 1, 1, 1, 24., .1]])), 0)
    assert "50%" in html and "Recovery/step +0.01000" in html and "Support L 1 R 1" in html


@pytest.mark.parametrize("maximum", [26, 100])
def test_export_knee_travel(maximum):
    from steadybot.training.mjlab_pipeline.exporter import _with_mit_output
    cfg = dict(load_overlay(Path("modes/universal_c/training.json"))["actuator"])
    cfg.update(wheel_velocity={"limit_rad_s": 24, "kd": .9}, dead_zone=0.)
    if maximum != 26:
        cfg["knee_max_deg"] = maximum
    mixed, _ = _with_mit_output(torch.nn.Identity(), {"actuator_config": cfg, "mit_mode": cfg["mit_mode"]})
    x = torch.zeros(2, 8)
    x[0, 1::4], x[1, 1::4] = -1., 1.
    expected = torch.deg2rad(torch.tensor([[-62., -62.], [maximum, maximum]]))
    torch.testing.assert_close(mixed(x)[:, 1::4], expected)


@pytest.mark.parametrize("limit", [18., 24., 28.])
def test_export_scales_wheels_once(limit):
    from steadybot.training.mjlab_pipeline.exporter import _with_mit_output
    cfg = dict(load_overlay(Path("modes/universal_c/training.json"))["actuator"])
    cfg.update(wheel_velocity={"limit_rad_s": limit, "kd": .45}, dead_zone=0.)
    mixed, units = _with_mit_output(torch.nn.Identity(), {"actuator_config": cfg, "mit_mode": cfg["mit_mode"]})
    x = torch.zeros(1, 8)
    x[0, 2::4] = torch.tensor([1., -.5])
    assert units == "joint_rad_wheel_rad_s"
    torch.testing.assert_close(mixed(x)[0, 2::4], x[0, 2::4] * limit)


def test_pitch_pulse_exempts_braking_jumps_and_stand():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump import pitch_disturbance

    state = SimpleNamespace(
        age=torch.full((8,), 3.05), phase=torch.zeros(8),
        task=torch.tensor([7, 8, 7, 4, 5, 0, 3, 6]),
        xyz=torch.tensor([[.4, 0, .2]]).repeat(8, 1),
        moving_cfg=dict(push_torque_nm=.45, push_duration_s=.12),
        mix=SimpleNamespace(goal_task=torch.arange(8) < 3,
                            distance=torch.tensor([1., 1., .35, 0., 0., 0., 0., 0.])),
    )
    at = torch.tensor([3., 3., 3., 3., 3., 3., -1., 2.])
    heading = torch.zeros(8)
    heading[1] = torch.pi / 2
    moment = pitch_disturbance(state, heading, at, torch.ones_like(at))
    torch.testing.assert_close(moment[:2, 0], torch.tensor([[0., .45, 0.], [-.45, 0., 0.]]))
    assert not moment[2:].any()


@pytest.mark.parametrize("profile", ["reach_terrain", "jump_mix"])
def test_total_tilt_curve_and_recovery_exception(profile):
    from steadybot.training.mjlab_pipeline.jump import tilt_credit, guard_ground_rewards
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path(f"modes/universal_c/{profile}.json")).document["jump"]
    degrees = torch.tensor([0., 3., 5., 6.5, 8., 10., 12., 13.2, 22., 30.])
    enabled = torch.arange(len(degrees)) != 9
    fraction, blocked = tilt_credit(degrees.deg2rad().cos(), enabled, cfg["universal"]["tilt_credit"])
    torch.testing.assert_close(fraction, torch.tensor([1., 1., .15, .08, .04, .01, 0., 0., 0., 1.]),
                               atol=1e-5, rtol=0)
    at_four, _ = tilt_credit(torch.tensor([4.]).deg2rad().cos(), enabled[:1], cfg["universal"]["tilt_credit"])
    torch.testing.assert_close(at_four, torch.tensor([.45]), atol=2e-5, rtol=0)
    assert blocked.nonzero().flatten().tolist() == [6, 7, 8]
    terms = {key: torch.full_like(degrees, 100.) for key in
             ("height", "support", "reach", "height_progress", "travel", "target", "level", "recovery")}
    terms["target"][7] = -4.
    terms["effort"] = torch.full_like(degrees, -.01)
    guard_ground_rewards(terms, blocked, torch.arange(len(degrees)) == 8)
    total = sum(terms.values())
    assert total[6] < 0 and total[7] < -4 and total[8] > 0
    assert total[9] > 700 and terms["target"][7] == -4


def test_tilt_viewer_separates_total_and_step():
    from steadybot.training.mjlab_pipeline.live_viewer import _tilt_status
    frame = dict(tilt_guard=[[.96, 0., True, -.01]], instant_reward=[-.025], episode_reward=[40.])
    html = _tilt_status(frame, 0)
    assert "Step reward -0.02500" in html and "Episode total +40.000" in html
    assert "bonuses blocked" in html and "before recovery -0.01500" in html
    assert "reset" in _tilt_status(dict(frame, done=[1]), 0)
    assert _tilt_status({}, 0) == ""


def test_tilt_limits_entry_and_braking_but_preserves_exit_cost():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    z = torch.zeros(3)
    j = SimpleNamespace(cfg=cfg, age=z, ticks=z.long(), xyz=torch.zeros(3, 3),
                        task=torch.full((3,), REACH), w=cfg["weights"], xy_speed=z,
                        yaw_rate=z, vz=z, support=torch.ones(len(z), 2, dtype=torch.bool), tilt_cosine=z+1, quiet=~z.bool())
    m = Exercises(j)
    m.end = z + 45
    m.goal_task.fill_(True)
    m.tilt_credit = m.motion_credit = torch.tensor([1., .4, 0.])
    inside = m.targets(j, .02, z.bool(), ~z.bool(), z)
    assert inside[0] > 0
    torch.testing.assert_close(inside, inside[0] * m.tilt_credit)
    m.distance.fill_(1.)
    outside = m.targets(j, .02, z.bool(), ~z.bool(), z)
    assert outside[0] < 0
    torch.testing.assert_close(outside, outside[0].expand(3))


@pytest.mark.parametrize("profile", ["reach_flat", "reach_terrain", "jump_mix"])
def test_ground_motion_balance_by_profile(profile, monkeypatch):
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path(f"modes/universal_c/{profile}.json")).document["jump"]
    z = torch.zeros(9)
    j = SimpleNamespace(cfg=cfg, age=z, ticks=z.long(), xyz=torch.zeros(9, 3),
                        task=torch.arange(9), w=cfg["weights"], manual=True, xy_speed=z, rising=z.bool(),
                        slot_age=z+1, terms={"apex": z+1}, skills=SimpleNamespace(rates=[1.]*4, reach_mastery=1.),
                        roll_cost=z, pitch_cost=z)
    m = Exercises(j)
    j.xyz[3, 0] = j.xyz[8, 0] = .5
    env = SimpleNamespace(step_dt=.02)
    if m.terrain is not None:
        from steadybot.training.mjlab_pipeline import universal
        monkeypatch.setattr(universal, "ground", lambda env, xy: xy[..., 0] * 0)
        j.wheels = [0, 1]
        j.slope_offsets = torch.tensor([[.15,0], [0,.15], [-.15,0], [0,-.15]])
        j.support = torch.ones(9, 2, dtype=torch.bool)
        j.yaw_rate = z
        env.scene = {"robot": SimpleNamespace(data=SimpleNamespace(heading_w=z))}
        j.phase = z.clone()
        j.departing, j.touchdown, j.stable_landing = z.bool(), z.bool(), z.bool()
        env.sim = SimpleNamespace(data=SimpleNamespace(geom_xpos=torch.zeros(9,2,3),
                                                        subtree_com=torch.zeros(9,1,3)))
        j.base = 0
        env.sim.mj_model = SimpleNamespace(body_subtreemass=[1.59])
        env.action_manager = SimpleNamespace(get_term=lambda _: SimpleNamespace(
            mit_diag=torch.zeros(9,8,4), _delivered_torque=torch.zeros(9,8)))
    def score(error):
        m.reward(j, env, z + error, z+1, ~z.bool(), ~z.bool(),
                 j.xyz[:, 0] == 0, z.bool(), ~z.bool(), j.xyz[:, :2], z+1)
        return torch.stack([j.terms[k] for k in ("travel", "level", "support")])
    if profile == "jump_mix":
        j.xyz[5, 0] = .5
        j.phase[5] = 3
        j.departing[5] = True
        score(0.)
        j.departing[5] = False
        env.sim.data.subtree_com[5, 0, 0] = .2
        j.touchdown[5] = True
        contact = score(0.)[0, 5]
        j.touchdown[5] = False
        j.stable_landing[5] = True
        env.sim.data.subtree_com[5, 0, 0] = .15
        paid = score(0.)[0, 5]
        assert j.terms["apex"][5].item() == pytest.approx(.5)
        j.stable_landing[5] = False
        assert (paid - contact).item() == pytest.approx(3.75 / env.step_dt)
        assert score(0.)[0, 5] == contact
        j.xyz[5, 0] = 0.
    normal = score(0.)
    low = score(.05)
    if profile != "reach_flat":
        assert m.height_mode == "all"
        assert j.terms["height_error"][3] < 0
        j.xyz[7, 0] = 1.
        m.reward(j, env, z, z+1, ~z.bool(), ~z.bool(),
                 j.xyz[:, 0] == 0, z.bool(), ~z.bool(), torch.zeros(9, 2), z+1)
        assert j.terms["level"][7] > 0 and j.terms["height"][7] > 0
        m.goal_task[7:] = True
        m.distance[7:] = .7
        score(.05)
        assert j.terms["travel"][7:].eq(0).all()
        flat = j.terms["travel"][3].clone()
        flat_error = j.terms["height_error"].clone()
        monkeypatch.setattr(universal, "ground", lambda env, xy: xy[..., 0] * .35)
        score(.05)
        assert j.terms["travel"][3] > flat
        assert j.terms["travel"][7:].eq(0).all()
        torch.testing.assert_close(j.terms["height_error"][3], flat_error[3] * .2)
        torch.testing.assert_close(j.terms["height_error"][:3], flat_error[:3])
        return
    assert m.ignore_height.tolist() == [False]*3 + [True]*6
    torch.testing.assert_close(low[:, 3:], normal[:, 3:])
    assert (low[:, :3] < normal[:, :3]).any()


def test_reach_grace_pauses_without_credit_and_expires_once():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    z = torch.zeros(5)
    j = SimpleNamespace(cfg=cfg, age=z, ticks=z.long(), xyz=torch.zeros(5, 3),
                        task=torch.full((5,), REACH), w=cfg["weights"], xy_speed=z.clone(),
                        yaw_rate=z.clone(), vz=z.clone(), tilt_cosine=z+1, quiet=~z.bool(),
                        support=torch.ones(5, 2, dtype=torch.bool))
    m = Exercises(j)
    m.end = z + 45
    m.goal_task.fill_(True)
    m.hold.fill_(1.)
    j.xy_speed[0], j.yaw_rate[1], j.vz[2], j.support[3, 0], j.tilt_cosine[4] = .21, -.41, .19, False, .93
    j.quiet = m.quiet_motion(j.xy_speed, j.yaw_rate)
    for _ in range(5):
        m.targets(j, .02, z.bool(), z.bool(), z)
        assert (m.hold == 1).all() and not m.reset_cost.any() and not m.hold_bonus.any()
    assert m.last_break.tolist() == [2, 4, 32, 8, 16]
    j.vz.zero_()
    j.support.fill_(True)
    j.tilt_cosine.fill_(1.)
    m.targets(j, .02, z.bool(), z.bool(), z)
    torch.testing.assert_close(m.reset_cost, torch.tensor([1.6, 1.6, 0., 0., 0.]))
    for _ in range(14):
        m.targets(j, .02, z.bool(), z.bool(), z)
        assert not m.reset_cost.any() and (m.hold[2:] == 1).all()
    m.targets(j, .02, z.bool(), ~z.bool(), z)
    torch.testing.assert_close(m.hold[2:], z[2:] + 1.02)
    j.vz[2] = .20
    m.targets(j, .02, z.bool(), j.vz == 0, z)
    assert m.hold[2] == 0 and m.reset_cost[2] > 0


def test_full_map_starts_and_goals():
    from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program
    program = load_scenario_program(Path("modes/universal_c/reach_terrain.json"))
    verify_map_starts(compile_scene_spec(program).compile(), program.document["jump"])


def verify_map_starts(model, cfg, n=4096):
    from types import SimpleNamespace as NS
    from steadybot.training.mjlab_pipeline.map_spawn import spawn_map, heights
    from steadybot.training.mjlab_pipeline.jump_mix import Exercises, REACH
    z = torch.zeros(n)
    ids = torch.arange(n)
    xyz = torch.zeros(n, 3)
    quat = torch.zeros(n, 4)
    joints = torch.zeros(n, 6)

    def write(pos, joint_ids, env_ids):
        joints[env_ids] = pos

    class Scene(dict):
        env_origins = torch.zeros(n, 3)

    names = [f"{side}_{joint}_joint" for side in ("left", "right")
             for joint in ("hip_roll", "hip", "knee")]
    scene = Scene(robot=NS(joint_names=names, write_joint_position_to_sim=write))
    env = NS(scene=scene, sim=NS(mj_model=model), device="cpu", num_envs=n,
             ppo_updates=499,
             cfg=NS(seed=42), steadybot_episode_counters=ids * 0, steadybot_episode_start_root_pos=xyz)
    j = NS(cfg=cfg, ticks=ids, skills=NS(reach_level=3), age=z, task=ids*0+REACH,
           xyz=torch.zeros(n, 3), commanded=torch.zeros(n, 3))
    mix = Exercises(j)
    torch.manual_seed(42)
    env.ppo_updates = 149
    spawn_map(env, ids, xyz, quat, cfg["universal"])
    assert not env.ascent.any() and (env.push_schedule[:, 0] < 0).all()
    assert xyz[:, :2].abs().max() <= 8
    env.ppo_updates = 150
    quat[:, 0], quat[:, 3] = torch.cos(ids.float()), torch.sin(ids.float())
    spawn_map(env, ids, xyz, quat, cfg["universal"])
    mix.reset(j, env, ids, quat)
    assert (j.commanded[:, 0] >= -1e-5).all()
    assert not env.ascent.any() and mix.target.abs().max() <= 23.001
    assert not heights(env.ground_grid, mix.target).any()
    assert (j.commanded[~env.ascent, 1] > 0).float().mean().item() == pytest.approx(.5, abs=.06)
    env.ppo_updates = 500
    quat[:, 0], quat[:, 3] = torch.cos(ids.float()), torch.sin(ids.float())
    spawn_map(env, ids, xyz, quat, cfg["universal"])
    mix.reset(j, env, ids, quat)
    assert (j.commanded[~env.ascent, 0] < 0).float().mean().item() == pytest.approx(.5, abs=.08)
    assert not env.ascent.any() and mix.target.abs().max() <= 23.001
    env.ppo_updates = 750
    quat[:, 0], quat[:, 3] = torch.cos(ids.float()), torch.sin(ids.float())
    spawn_map(env, ids, xyz, quat, cfg["universal"])
    mix.reset(j, env, ids, quat)
    assert env.ascent.float().mean().item() == pytest.approx(.25, abs=.03)
    assert j.commanded[env.ascent, 1].abs().max() < 1e-5
    assert (mix.target.abs() <= 127.001).all()
    dist = (mix.target - xyz[:, :2]).norm(dim=1)
    assert dist.min() >= 1.499 and dist.max() <= 15.001
    torch.testing.assert_close(dist, mix.distance, atol=2e-5, rtol=0.)
    assert (joints[:, 1::3].abs() <= .349).all()
    assert ((joints[:, 2::3] >= -1.08) & (joints[:, 2::3] <= .4537)).all()
    assert (xyz[:, :2].abs().amax(0) > 125).all()
    quadrants = (xyz[:, 0] > 0).long() + 2 * (xyz[:, 1] > 0).long()
    assert (quadrants.bincount() > n * .19).all()
    unit = mix.offset / dist[:, None]
    h = lambda t: heights(env.ground_grid, xyz[:, :2] + t * unit)
    climbs = ((h(1.5) - h(.4)) >= .399) & ((h(.4) - h(0)).abs() < .091)
    print("quadrants", quadrants.bincount(), "approaches", climbs.sum(), "near edge", (xyz[:, :2].abs().amax(1)>112).sum())
    assert climbs[env.ascent].all()
    assert (h(2.5)[env.ascent] > h(1.5)[env.ascent] + .049).all()
    saved = xyz.clone(), quat.clone(), joints.clone()
    env.steadybot_episode_counters[::2] += 1
    spawn_map(env, ids[::2], xyz[::2], quat[::2], cfg["universal"])
    assert torch.equal(saved[0][1::2], xyz[1::2])
    assert (saved[0][::2, :2] != xyz[::2, :2]).any(1).all()
    return saved


def test_whole_map_lr_across_resume_and_stage_boundary():
    import json
    from steadybot.training.mjlab_pipeline.universal import cosine_lr
    root = Path("modes/universal_c")
    rates = []
    for profile, overlay, start, count in (
        ("reach_terrain", "terrain_training", 0, 3500),
        ("jump_mix", "jump_mix_training", 3500, 7500),
    ):
        cfg = json.loads((root / f"{profile}.json").read_text())["jump"]["universal"]
        initial = load_overlay(root / f"{overlay}.json")["ppo"]["learning_rate"]
        assert cfg.get("lr_start_step", 0) == start and cfg["lr_steps"] == count
        rates.extend(cosine_lr(initial, cfg, i) for i in range(start, start + count))
        assert cosine_lr(initial, cfg, start + count) == cfg["lr_floor"]
    assert rates[0] == 8e-6 and rates[3499] == 1.6e-6
    assert rates[3500:9701] == [5e-6] * 6201
    assert rates[9701] < rates[9700] and rates[-1] == 8e-7
    for stage in (rates[:3500], rates[3500:]):
        assert all(a >= b for a, b in zip(stage, stage[1:]))
    assert rates[1750] == pytest.approx(4.8e-6, abs=2e-9)
    assert rates[10350] == pytest.approx(2.9e-6, abs=3e-9)


def test_turn_reward_requires_yaw_and_new_best_and_only_relaxes_stall():
    from steadybot.training.mjlab_pipeline.jump_mix import turn_feedback, travel_score

    cfg = {"turn_per_rad": 2.5, "away_per_rad": 1.}
    angle = torch.tensor([60., -60., 45., 30., 15., 60., 60., 60., 60., 60.])
    yaw = torch.tensor([1., -1., 1., 1., 1., 0., -1., 1., 1., 1.])
    prev = angle.abs().deg2rad() + .02
    prev[6] -= .04
    prev[7] -= .02
    best = prev.clone()
    best[8] -= .1
    active = torch.arange(len(angle)) != 9
    _, _, weight, bonus, away = turn_feedback(
        angle, prev, best, yaw, active, torch.ones_like(angle), .02, cfg
    )
    torch.testing.assert_close(weight, torch.tensor([0., 0., 0., .5, 1., 1., 1., 1., 0., 1.]))
    torch.testing.assert_close(bonus[:5], torch.full((5,), 2.5))
    assert not bonus[5:].any()
    assert away.count_nonzero() == 1 and away[6].item() == pytest.approx(1.)
    cmd = torch.ones(len(angle), 2)
    w = dict(speed_match=6., direction=1.5, ignore=2., reverse=2.)
    _, cost, _, _ = travel_score(cmd, cmd * 0, angle.abs(), w, weight)
    torch.testing.assert_close(cost, 2 * weight)
    _, reverse, _, _ = travel_score(cmd, -cmd, angle.abs(), w, weight)
    torch.testing.assert_close(reverse, cost + 2)


def test_direct_drive_shaping():
    from steadybot.training.mjlab_pipeline.jump_mix import final_approach_reward, travel_score
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    w, s = cfg["weights"], cfg["universal"]["drive_shaping"]
    v = torch.tensor([[x, 0.] for x in (-.2, 0., .2, .4, .6, .8, 1.)])
    cmd = torch.zeros_like(v)
    cmd[:, 0] = 1.
    age = torch.full((len(v),), 3.)
    old = travel_score(cmd, v, age, w)[0]
    reward, cost, quality, _ = travel_score(cmd, v, age, w, linear_share=s["linear_share"])
    assert reward[0] == reward[1] == 0 and cost[0] > cost[1]
    assert (reward[2:-1] > old[2:-1]).all() and (quality[2:].diff() > 0).all()
    hill = travel_score(cmd * (1 - s["uphill_relief"]), v, age, w, linear_share=s["linear_share"])
    assert hill[2].argmax() == 4 and hill[1][4] == 0
    z = torch.zeros(6)
    r = final_approach_reward(torch.tensor([.35, .45, .45, .45, .75, .45]), z + .35,
        torch.tensor([0., 0., .004, .004, 0., 0.]), torch.tensor([0., 0., .2, .8, 0., 0.]),
        torch.tensor([0., 0., 0., 0., 0., .5]), z + 2, .02, s, w)
    assert r[1] < 0 < r[2] and not r[[0, 3, 4, 5]].any()


def test_evaluation_spawn_schedule():
    from steadybot.training.mjlab_pipeline.universal import evaluation_updates
    assert evaluation_updates(Path("initial.pt"), None) == 0
    assert evaluation_updates(Path("model_498.pt"), None) == 499
    assert evaluation_updates(Path("model_499.pt"), None) == 500
    assert evaluation_updates(Path("latest.pt"), 750) == 750


def test_learned_pool():
    a = model()
    kv = torch.randn(32, 2, 8, 8)
    torch.testing.assert_close(a.pooled(a.weighted(kv).sum(0)), kv.mean(0))
    x = torch.randn(3, 2, 60)
    state = torch.randn(528, 2, 64)
    latent, _, age = a.sequence(x, state, torch.full((2,), 512))
    latent.square().mean().backward()
    assert a.pool["query"].grad.abs().sum() > 0
    assert (age == 512).all()
    assert a.scales[0].ends.tolist() == [32, 128, 256, 512]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@torch.inference_mode()
def test_pool_snapshot_matches_pre_action_history(device):
    from steadybot.training.mjlab_pipeline.universal_view import pooling_panel
    actor = model().to(device)
    actor.diagnostics = True
    actor.cache_backend = "graph"
    actor.pool["query"].normal_(std=.7)
    obs = torch.randn(3, 60, device=device)
    state = actor.empty_state(obs, 3).normal_()
    state[-1, :, 0] = obs.new_tensor([31, 0, 512])
    actor.reset(hidden_state=state)
    ids = torch.tensor([2, 0], device=device)
    for step in range(3):
        before = actor.get_hidden_state()[16:-1, ids].reshape(512, 2, 8, 8).float().flip(0)
        actor({"actor": obs})
        weights, age = actor.pool_snapshot(ids)
        assert age.tolist() == [512, 31 + step]
        for lo, hi in ((0, 32), (32, 128), (128, 256), (256, 512)):
            kv = before[lo:hi]
            part = weights[..., lo:hi].permute(2, 0, 1)
            expected = actor.pooled(actor.weighted(kv).sum(0))
            expected *= (age >= hi)[:, None, None]
            torch.testing.assert_close((part[..., None] * kv).sum(0), expected)
    actor.reset(torch.tensor([False, False, True], device=device))
    actor({"actor": obs})
    weights, age = actor.pool_snapshot(ids)
    assert age[0] == 0 and not weights[0].any()
    frame = dict(pool_weights=weights.cpu().numpy(), pool_age=age.cpu().numpy())
    assert "collecting 0/32" in pooling_panel(frame, 0, 0)
    panel = pooling_panel(frame, 1, 6)
    assert "Wheels" in panel and "Peak" in panel and "collecting 2/96" in panel


def test_stand_to_reach_snapshot_layout():
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.live_bridge import stage_fields
    from steadybot.training.mjlab_pipeline.live_viewer import _reach_label
    env = SimpleNamespace(ppo_updates=149)
    jump = SimpleNamespace(skills=SimpleNamespace(focus="reach_terrain"), age=torch.zeros(2),
                           cfg={"universal": {"map_spawn": {"stand_updates": 150}}})
    before = stage_fields(env, jump)
    env.ppo_updates = 150
    after = stage_fields(env, jump)
    assert _reach_label(before) == "Stand · flat"
    assert _reach_label(after) == "ReachPoint · mountains"
    jump.cfg["universal"]["map_spawn"]["flat_until"] = 750
    for update in (150, 499, 500, 749):
        env.ppo_updates = update
        assert _reach_label(stage_fields(env, jump)) == "ReachPoint · flat"
    env.ppo_updates = 750
    assert _reach_label(stage_fields(env, jump)) == "ReachPoint · mountains"
    assert before.keys() == after.keys()
    for key in before:
        assert before[key].shape == after[key].shape and before[key].dtype == after[key].dtype


def test_universal_body_mass():
    import json
    import numpy as np
    for name in ("reach_terrain", "jump_mix"):
        from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
        profile = load_scenario_program(Path(f"modes/universal_c/{name}.json")).document["jump"]["universal"]
        m = centered_spec(.14, .2, True, profile["geometry"], base_mass_kg=profile["base_mass_kg"]).compile()
        base = m.body("base")
        assert base.mass[0] == pytest.approx(1.8)
        assert base.subtreemass[0] == pytest.approx(2.340002)
        np.testing.assert_allclose(base.inertia, np.array([.010, .015, .018]) * 1.8 / 1.05)


@pytest.mark.parametrize("height", [.151, .200, .242])
@pytest.mark.parametrize("mass", [1.8, 2.5])
def test_symmetric_pose_com_stays_over_wheel_axle(height, mass):
    import mujoco
    import numpy as np
    from steadybot.training.mjlab_pipeline.hardware import LINK, HEIGHT_OFFSET

    model = centered_spec(LINK, .2, True, "planar_v4", 100, base_mass_kg=mass).compile()
    data = mujoco.MjData(model)
    data.qpos[2] = height
    hip = np.arccos((height - HEIGHT_OFFSET) / (2 * LINK)) - np.deg2rad(50)
    for side in ("left", "right"):
        data.joint(f"{side}_hip_joint").qpos[0] = hip
        data.joint(f"{side}_knee_joint").qpos[0] = -2 * hip
    mujoco.mj_forward(model, data)
    axle = (data.body("left_wheel").xpos + data.body("right_wheel").xpos) / 2
    # Compare against the original balanced 2.5 kg chassis at the same pose.
    offset = data.subtree_com[0, 0] - axle[0]
    restored = (offset * model.body("base").subtreemass[0] + (2.5 - mass) * .005) / 3.040002
    assert abs(restored) < (.0003 if height == .2 else .001)
    assert abs(offset) < .003


def test_shared_hardware_chassis_com_from_hip_midpoint():
    import numpy as np
    from steadybot.training.mjlab_pipeline.robot import get_steadybot_cfg
    from steadybot.training.mjlab_pipeline.hardware import LEGS
    for spec in (get_steadybot_cfg().spec_fn(), centered_spec(.14, .2, True, "planar_v4", 100)):
        model = spec.compile()
        midpoint = sum(model.body(side + "_hip_roll_carrier").pos for side in ("left", "right")) / 2
        np.testing.assert_allclose(model.body("base").ipos - midpoint, [.005, 0, .020])
        for side in ("left", "right"):
            assert model.body(side + "_wheel").pos[2] == pytest.approx(-LEGS["link_m"])
        assert model.body("base").mass[0] == pytest.approx(1.8)


@pytest.mark.parametrize("profile", ["reach_terrain", "jump_mix"])
def test_braking_distinguishes_orbit_from_approach_and_pivot(profile):
    from steadybot.training.mjlab_pipeline.jump_mix import braking_cost
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = load_scenario_program(Path(f"modes/universal_c/{profile}.json")).document
    braking = cfg["jump"]["universal"]["drive_shaping"]["braking"]
    distance = torch.tensor([.555] * 5 + [.3, .3, .71])
    speed = torch.tensor([.651, .651, .30, 0., .651, .20, .20, .651])
    along = torch.tensor([0., .651, .30, 0., 0., 0., 0., 0.])
    yaw = torch.tensor([1.62, 0., 0., 1.62, -1.62, .4, 1.62, 1.62])
    limit, lateral, cost = braking_cost(distance, distance * 0 + .35, speed, along,
                                         yaw, .2, .4, braking)
    assert .2 < limit[0] < .5 and limit[5] == .2
    assert lateral[0] == speed[0] and lateral[1] == 0
    assert cost[0] == cost[4] > cost[1] > 0
    assert cost[6] > 0 and not cost[[2, 3, 5, 7]].any()


def test_sustained_orbit_requires_sideways_travel_without_progress():
    from steadybot.training.mjlab_pipeline.jump_mix import orbit_feedback

    # Both directions, pivot, straight approach, inward spiral, FollowPoint,
    # already inside, distant motion and alternating balance corrections.
    speed = torch.tensor([.75, -.75, 0., 0., .75, .75, .75, .75, 0.])
    radius = torch.full_like(speed, .35)
    reach = torch.arange(len(speed)) != 5
    arc = closing = torch.zeros_like(speed)
    for step in range(101):
        t = .02 * step
        angle = speed * t
        angle[-1] = .005 * (-1)**step
        r = torch.tensor([.53, .53, .53, .9-.2*t, .9-.2*t, .53, .30, 2., .53])
        xy = r[:, None] * torch.stack((angle.cos(), angle.sin()), 1)
        if step:
            arc, closing, risk = orbit_feedback(prev, xy, -xy, r, radius, reach, .02, arc, closing)
        prev = xy
    assert (risk[:2] > .95).all()
    assert not risk[2:].any()
    assert closing[4] > .15
    _, _, cleared = orbit_feedback(xy, xy, -xy, radius, radius, reach, .02, arc, closing)
    assert not cleared.any()


def test_torque_resume_and_adaptive_smoothing():
    from steadybot.training.mjlab_pipeline.mit import wheel_limit_upgrade
    from steadybot.training.mjlab_pipeline.jump import oscillation_scale
    old = {"wheel": {"kt_nm_a": .45, "torque_limit_nm": 3.2}}
    new = {"wheel": {"kt_nm_a": .45, "torque_limit_nm": 4.8}}
    assert wheel_limit_upgrade(old, new)
    assert not wheel_limit_upgrade(old, {**new, "hip": {}})
    x = torch.tensor
    scale = oscillation_scale(x([1., 1., .95, 1., 1.]), x([0., 0., 0., -2., 0.]),
                              x([False]*4 + [True]), x([.04, .06, .06, .06, .06]), .02)
    torch.testing.assert_close(scale, x([0., 1., .15, .15, .1]))


def test_jump_mix_retention_preserves_reserved_cohorts():
    from steadybot.training.mjlab_pipeline.universal import Curriculum

    weights = [5, 6, 5, 5, 42, 18, 5, 7, 7]
    c = Curriculum(weights, "jump_mix")
    c.observe([0]*11, [127]*11)
    assert c.mix() == weights
    c.observe([0]*11, [256]*11)
    adjusted = c.mix()
    assert adjusted[0] > weights[0] and adjusted[7] > weights[7]
    assert adjusted[4:6] == weights[4:6] and sum(adjusted) == pytest.approx(100)
    assert all(v >= .75 * w for v, w in zip(adjusted, weights))
    restored = Curriculum(weights, "jump_mix")
    restored.restore(vars(c), False)
    assert restored.mix() == adjusted
    for _ in range(10):
        restored.observe([256]*11, [256]*11)
    assert restored.mix() == weights


def test_jump_height_split_and_accuracy():
    import torch
    from steadybot.training.mjlab_pipeline.jump import jump_accuracy, jump_height_bonus
    weights = dict(jump_height=8., shortfall=3.)
    peak = torch.tensor([.03, .10, .12])
    goal = torch.full_like(peak, .10)
    event = torch.ones_like(peak, dtype=torch.bool)
    def score(top, stable):
        return jump_height_bonus(peak, goal, top, stable, .1, weights)
    torch.testing.assert_close(score(event, ~event), torch.tensor([1.2, 4., 4.]))
    torch.testing.assert_close(score(~event, event), torch.tensor([-.9, 4., 4.]))
    assert score(~event, ~event).count_nonzero() == 0
    assert jump_accuracy(peak, goal)[0].item() == pytest.approx(1.75)


def test_moving_jump_routes_and_flight():
    from types import SimpleNamespace as NS
    from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program
    from steadybot.training.mjlab_pipeline.map_spawn import spawn_map, heights
    from steadybot.training.mjlab_pipeline.jump_mix import MOVING, jump_groups, flight_credit
    program = load_scenario_program(Path("modes/universal_c/jump_mix.json"))
    model = compile_scene_spec(program).compile()
    cfg = program.document["jump"]
    u = cfg["universal"]
    n = 16384
    z = torch.zeros(n)
    ids = torch.arange(n)
    xyz = torch.zeros(n, 3)
    quat = torch.zeros(n, 4)
    joints = torch.zeros(n, 6)

    def write(pos, joint_ids, env_ids):
        joints[env_ids] = pos

    class Scene(dict):
        env_origins = torch.zeros(n, 3)

    names = [f"{side}_{joint}_joint" for side in ("left", "right")
             for joint in ("hip_roll", "hip", "knee")]
    scene = Scene(robot=NS(joint_names=names, write_joint_position_to_sim=write))
    env = NS(scene=scene, sim=NS(mj_model=model), device="cpu", num_envs=n,
             ppo_updates=499,
             cfg=NS(seed=42), steadybot_episode_counters=ids * 0, steadybot_episode_start_root_pos=xyz)
    groups = jump_groups(ids, n, cfg["mix"]["percent"], u["get_up"]["jump_fraction"],
                         True, world_fraction=u["get_up"]["world_fraction"])
    env.jump = NS(jump_groups=groups)
    quat[:, 0] = 1.
    spawn_map(env, ids, xyz, quat, u)
    assert not env.ascent[groups != MOVING].any()
    fraction = env.ascent[groups == MOVING].float().mean().item()
    print("Moving jump uphill fraction", fraction)
    assert fraction == pytest.approx(.4, abs=.035)
    yaw = 2 * torch.atan2(quat[env.ascent, 3], quat[env.ascent, 0])
    offset = torch.stack((yaw.cos(), yaw.sin()), 1)
    xy = xyz[env.ascent, :2]
    assert (heights(env.ground_grid, xy + offset * 1.5)
            - heights(env.ground_grid, xy + offset * .4) > .39).all()
    env.jump.evaluation = True
    spawn_map(env, ids, xyz, quat, u)
    assert not env.ascent.any()
    delta = torch.tensor([[.2, 0], [.2, 0], [-.2, 0], [0, .2]])
    gain = flight_credit(delta, torch.tensor([[1., 0.]]), torch.tensor([0., .05, .05, .05]),
                         u["moving_jump_reward"])
    torch.testing.assert_close(gain, torch.tensor([5., 11., 0., 0.]))


def test_cloning_replays_history_and_preserves_ppo_buffers():
    from steadybot.training.mjlab_pipeline.sequence_bc import loss
    from steadybot.training.mjlab_pipeline.mopd import GradientWindow
    from types import SimpleNamespace
    actor = model()
    frames = torch.randn(126, 2, 70)
    frames[..., 69] = 1
    frames[:102, 1, 69] = 0
    with torch.no_grad():
        for i, start in enumerate((0, 102)):
            x = frames[start:, i:i+1, :60]
            state = actor.empty_state(x, 1)
            z, _, _ = actor.sequence(x, state[:-1], state[-1, :, 0],
                                     torch.zeros(len(x), 1, dtype=torch.bool))
            frames[start:, i:i+1, 60:68] = actor.mlp(actor.actor_features(z))
    assert loss(actor, (frames, 110)).item() < 1e-10
    frames[110:, :, 60:68] += .2
    optimizer = torch.optim.SGD(actor.parameters(), lr=.01)
    window = GradientWindow(optimizer)
    for p in actor.parameters():
        p.grad = torch.zeros_like(p)
    window.add()
    weight = actor.mlp[-1].weight
    before = weight.detach().clone()
    replay = SimpleNamespace(batch=lambda device, worlds: (frames, 110))
    assert float(window.rehearse(actor, replay)) == pytest.approx(.04, abs=1e-6)
    assert weight.grad.count_nonzero() == 0
    window.apply()
    assert not torch.equal(before, weight)
