from pathlib import Path
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np
import pytest
import torch
import mjlab.tasks  # noqa: F401
from steadybot.training.mjlab_pipeline import jump, scenario_runtime
from steadybot.training.mjlab_pipeline.robot import get_steadybot_spec

from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

CFG = load_scenario_program(Path("modes/jump_mit/scenario.json")).document["jump"]


def test_independent_commands():
    xyz = jump.bound_xyz(
        torch.tensor([[1.0, 0.0, 1.0], [3.0, 4.0, 2.0], [0.0, 0.0, -1.0]])
    )
    torch.testing.assert_close(
        xyz, torch.tensor([[1.0, 0.0, 1.0], [0.6, 0.8, 1.0], [0.0, 0.0, 0.0]])
    )
    h, a = jump.targets(torch.tensor([0.0, 0.2, 0.5, 0.75, 1.0]), CFG)
    assert h[:3].tolist() == pytest.approx(CFG["heights_m"])
    assert a.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.055, 0.1])


@pytest.mark.parametrize("length", [0.1, 0.12, CFG["link_m"]])
def test_mounts_and_pose_clearance(length):
    old = get_steadybot_spec().compile()
    m = jump.centered_spec(length).compile()
    assert m.body("base").pos[2] == pytest.approx(
        {0.1: 0.15356, 0.12: 0.17927, 0.14: 0.200}[length]
    )
    np.testing.assert_allclose(m.body_mass, old.body_mass)
    np.testing.assert_allclose(m.jnt_range, old.jnt_range)
    d = mj.MjData(m)
    for side in ["left", "right"]:
        name = side + "_hip_roll_carrier"
        np.testing.assert_allclose(m.body(name).pos - old.body(name).pos, [0, 0, 0.055])
        for body in ("lower_leg", "wheel"):
            assert m.body(side + "_" + body).pos[2] == pytest.approx(-length)
        for part in ("upper", "lower"):
            assert m.geom(side + "_" + part + "_link_geom").size[1] == pytest.approx(
                length / 2
            )
    lo, neutral, hi = {
        0.1: (0.115, 0.15356, 0.18),
        0.12: (0.133, 0.17927, 0.211),
        0.14: CFG["heights_m"],
    }[length]
    assert m.body("base").pos[2] == pytest.approx(neutral)
    for h in [neutral, *np.linspace(lo, hi, 21)]:
        # Symmetric stance keeps the axles vertically under the pivots.
        hip, knee = jump.stance_angles(length, h)
        d.qpos[2] = h
        for side in ["left", "right"]:
            for name, q in [("hip", hip), ("knee", knee)]:
                joint = side + "_" + name + "_joint"
                assert m.joint(joint).range[0] <= q <= m.joint(joint).range[1]
                d.joint(joint).qpos[0] = q
        mj.mj_forward(m, d)
        assert not d.ncon
        assert d.body("left_wheel").xpos[2] == pytest.approx(0.075, abs=1e-5)


@pytest.fixture
def simulation(monkeypatch):
    z = torch.zeros
    robot = NS(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.15356]]),
        heading_w=z(1),
        root_link_lin_vel_w=z(1, 3),
        root_link_ang_vel_w=z(1, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
    )
    sim = NS(geom_xpos=z(1, 2, 3), geom_xmat=z(1, 2, 9), subtree_com=z(1, 1, 3))
    model = NS(body=lambda _: NS(id=0), geom=lambda s: NS(id=int("right" in s)))

    class Scene(dict):
        env_origins = z(1, 3)

    env = NS(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        scene=Scene(robot=NS(data=robot)),
        sim=NS(data=sim, mj_model=model),
        action_manager=NS(
            action=z(1, 8),
            prev_action=z(1, 8),
            get_term=lambda _: NS(_delivered_torque=z(1, 8)),
        ),
    )
    j = jump.Jump(env, {**CFG, "residual": False})
    j.manual = True
    j.xyz[:, 2] = 1.0
    monkeypatch.setattr(
        scenario_runtime,
        "contact_count",
        lambda *a: (sim.geom_xpos[:, 0, 2] <= 0.075).float(),
    )

    def tick(n, rise=0.0, gap=0.0):
        sim.geom_xpos[:, :, 2] = 0.075 + gap
        sim.subtree_com[:, :, 2] = 0.15 + rise
        for _ in range(n):
            j.update(env)

    return j, robot, tick


def test_first_shell_or_leg_contact_ends_episode(simulation, monkeypatch):
    j, robot, tick = simulation
    j.fall_on_body_contact = True
    from steadybot.training.mjlab_pipeline import universal
    j.shell_id = 0
    j.shell_corners = torch.zeros(8, 3)
    # The fixture places geom 0 at z=75 mm.
    floor = torch.zeros(1, 8)
    monkeypatch.setattr(universal, "ground", lambda env, xy: floor)
    j.xyz[:, 2] = 0.2
    shell = torch.ones(1)
    leg = torch.zeros(1)

    def contacts(env, parts, objects):
        if parts == ("base_collision",):
            return shell
        if "left_lower_link_geom" in parts:
            return leg
        return torch.ones(1)  # wheels

    monkeypatch.setattr(
        scenario_runtime, "contact_count",
        contacts,
    )
    shell.zero_()
    floor[:, 0] = 0.073
    tick(1)
    assert not j.fall.item()
    leg.fill_(1)
    tick(1)
    assert j.fall.item() and j.terms["failure"].item() < 0
    leg.zero_()
    shell.fill_(1)
    tick(1)
    assert j.fall.item() and j.terms["failure"].item() < 0
    shell.zero_()
    floor[:, 0] = 0.076
    tick(1)
    assert j.fall.item()


def test_repeat_after_stable_landing(simulation):
    j, robot, tick = simulation
    tick(40)
    assert j.phase.item() == 2 and j.wins.item() == 0
    tick(1, 0.02, 0.01)
    tick(1, 0.05, 0.03)
    assert j.terms["takeoff"].item() * 0.02 >= 1.5
    assert j.terms["height"].item() == 0
    tick(1, 0.1, 0.07)
    tick(1, 0.03, 0.01)
    tick(1)
    assert j.terms["apex"].item() == 0
    tick(14)
    assert j.wins.item() == 0 and j.attempts.item() == 1
    tick(1)
    assert j.wins.item() == 1
    assert j.terms["landing"].item() * 0.02 >= 3
    assert j.terms["apex"].item() * 0.02 == pytest.approx(0.4)
    tick(1)
    assert j.terms["landing"].item() == 0
    assert j.attempts.item() == 2
    tick(50, 0.04)
    assert j.wins.item() == 1
    assert j.landings.item() == 1
    robot.projected_gravity_b[:, 2] = 0
    tick(1)
    assert sum(j.terms.values()).item() * 0.02 == pytest.approx(-8)


def test_z_changes_on_episode_clock_without_changing_xy():
    model = NS(body=lambda _: NS(id=0), geom=lambda _: NS(id=0))
    env = NS(
        num_envs=128,
        device="cpu",
        step_dt=0.02,
        max_episode_length=3250,
        sim=NS(mj_model=model),
        cfg=NS(seed=17),
        steadybot_episode_counters=torch.zeros(128, dtype=torch.long),
    )
    ids = torch.arange(128)
    j = jump.Jump(env, {k: v for k, v in CFG.items() if k != "mix"})
    j.level = 3
    j.reset(env, ids)
    assert j.interval == 1000
    original = j.commanded.clone()
    j.ticks.fill_(999)
    j.refresh_z()
    torch.testing.assert_close(j.commanded, original)
    j.phase[0] = 3
    j.ticks += 1
    j.refresh_z()
    assert j.commanded[0, 2] == original[0, 2]
    j.phase.zero_()
    j.ticks += 1
    j.refresh_z()
    assert (j.commanded[:, 2] != original[:, 2]).all()
    for t in (2000, 3000):
        before = j.commanded.clone()
        j.ticks.fill_(t)
        j.refresh_z()
        assert (j.commanded[:, 2] != before[:, 2]).all()
        assert (j.commanded[:, 2] <= 0.65).all()
        torch.testing.assert_close(j.commanded[:, :2], original[:, :2])
    j.reset(env, ids[:1])
    assert j.ticks[0] == 0 and j.applied_slot[0] == 0 and j.applied_slot[1] == 3


def test_stage_mix_and_recovery():
    from steadybot.training.mjlab_pipeline.jump_skills import Skills, MIX

    skills = Skills()
    for stage, mix in enumerate(MIX, 1):
        assert skills.level == stage and skills.mix() == list(mix)
        for _ in range(2):
            skills.observe([100] * 7, [100] * 7)
    for _ in range(2):
        skills.observe([100, 75, 100, 100, 100, 100, 100], [100] * 7)
    assert skills.mix() == [20, 25, 10, 10, 15, 20]
    for _ in range(5):
        skills.observe([100] * 7, [100] * 7)
    assert skills.mix() == list(MIX[-1])


def test_stage_requires_return_then_landing_then_accuracy():
    from steadybot.training.mjlab_pipeline.jump_skills import Skills

    skills = Skills()
    skills.level = 2
    for _ in range(3):
        skills.observe([95, 85, 85, 80, 0, 0, 0], [100] * 7)
    assert skills.level == 2
    for _ in range(4):
        skills.observe([95, 85, 85, 80, 90, 65, 0], [100] * 7)
    assert skills.level == 4
    for _ in range(3):
        skills.observe([95, 85, 85, 80, 90, 65, 55], [100] * 7)
    assert skills.level == 4


def test_draws_follow_mix_and_use_independent_z():
    from steadybot.training.mjlab_pipeline.jump_skills import MIX, Skills

    j = object.__new__(jump.Jump)
    j.skills = Skills()
    samples = torch.full((100, 4), 0.5)
    samples[:, 0] = (torch.arange(100) + 0.5) / 100
    for level, weights in enumerate(MIX, 1):
        j.level = level
        task, xyz = j.draw(samples)
        assert torch.bincount(task, minlength=6).tolist() == list(weights)
        assert ((xyz[:, 2] > 0.5) == (task >= 4)).all()
        assert ((xyz[:, :2].norm(dim=1) > 0) == ((task == 3) | (task == 5))).all()


def test_ignored_jump_and_missed_attempt_cannot_farm_stance(simulation):
    j, robot, tick = simulation
    robot.root_link_pos_w[:, 2] = 0.200
    tick(30, gap=0.01)
    assert j.attempts.item() == 0
    assert sum(j.terms.values()).item() == pytest.approx(-1.5)
    tick(70, gap=0.01)
    assert j.total[1].item() == 1
    total = 0.0
    for _ in range(60):
        tick(1)
        total += sum(j.terms.values()).item() * 0.02
    assert j.attempts.item() == 1 and j.landings.item() == 0
    assert total <= -1


def test_crouch_has_smooth_reference_and_single_bonus(simulation):
    j, robot, tick = simulation
    j.xyz.zero_()
    j.old_height.fill_(0.200)
    tick(15)
    assert j.height.item() == pytest.approx(0.1755)
    assert j.terms["wobble"].item() == 0
    robot.root_link_pos_w[:, 2] = 0.151
    credit = 0.0
    for _ in range(120):
        tick(1)
        credit += j.terms["reach"].item() * 0.02
    assert j.height.item() == pytest.approx(0.151)
    assert j.terms["height"].item() == pytest.approx(3.0)
    assert credit == pytest.approx(0.5)


def test_landing_timeout_allows_retry_without_apex_credit(simulation):
    j, robot, tick = simulation
    tick(40)
    tick(1, 0.02, 0.01)
    tick(1, 0.05, 0.03)
    tick(1)
    assert j.phase.item() == 4
    robot.projected_gravity_b[:, 2] = -0.9
    tick(103)
    assert j.phase.item() == 0
    assert j.total.tolist() == [0.0, 1.0, 0.0]
    assert j.landings.item() == 0


def test_best_skills_preserves_better_checkpoint(tmp_path):
    from steadybot.training.mjlab_pipeline.jump_eval import save_best

    f = tmp_path / "initial.pt"
    f.write_bytes(b"first")
    report = {
        f"x{x}_z{z}": dict(
            survival=1.0,
            height_held=1.0,
            forward_m_s=0.5,
            stable_landing=0.0,
            landed=0.0,
            repeated=0.0,
        )
        for x, z in [(0.0, 0.2), (0.0, 0.0), (0.0, 0.5), (0.5, 0.2), (0.0, 1.0)]
    }
    report["x0.0_z0.0"]["return"] = 1.0
    save_best(f, report, 0)
    report["x0.0_z0.0"]["height_held"] = 0.0
    f.write_bytes(b"second")
    save_best(f, report, 100)
    assert (tmp_path / "best_skills.pt").read_bytes() == b"first"


def test_rotating_in_place_does_not_count_as_standing(simulation):
    j, robot, tick = simulation
    j.xyz[:, 2] = 0.2
    robot.root_link_pos_w[:, 2] = 0.200
    robot.root_link_ang_vel_w[:, 2] = 3.74
    tick(100)
    assert not j.quiet.item() and not j.reached.item()
    assert sum(j.terms.values()).item() < 0
    robot.root_link_ang_vel_w[:, 2] = 0
    tick(120)
    assert j.quiet.item() and j.reached.item()
    assert sum(j.terms.values()).item() > 5


def test_turn_allowance_is_directional_and_spin_cost_does_not_plateau():
    commands = torch.tensor([[0.0, 0.5, 0.2]] * 2 + [[0.0, 0.0, 0.2]] * 3)
    spin, drift = jump.motion_cost(
        commands, torch.tensor([1.0, -1.0, 0.1, 3.0, 4.0]), torch.full((5,), 0.3)
    )
    assert spin[0] == spin[2] == 0 and 0 < spin[1] < spin[3] < spin[4]
    assert drift[0] == 0 and drift[2] > 0


def test_world_direction_is_aligned_after_quarter_turn(simulation):
    j, robot, tick = simulation
    j.manual = False
    j.mix = None
    j.keys = jump.TERMS
    j.counts = torch.zeros(2, 7)
    j.interval = 0
    j.commanded[0] = torch.tensor([0.0, 0.5, 0.2])
    tick(1)
    robot.heading_w.fill_(np.pi / 2)
    tick(1)
    torch.testing.assert_close(j.xyz[0], torch.tensor([0.5, 0.0, 0.2]))


def test_neutral_height_and_interpolation():
    heights, _ = jump.targets(torch.tensor([0.0, 0.1, 0.2, 0.3, 0.5]), CFG)
    assert heights.tolist() == pytest.approx([0.151, 0.1755, 0.2, 0.214, 0.242])
    assert jump.centered_spec(0.14, 0.215).compile().body("base").pos[
        2
    ] == pytest.approx(0.215)


def test_drift_outweighs_perfect_height(simulation):
    j, robot, tick = simulation
    robot.root_link_pos_w[:, 2] = 0.2
    j.xyz[:, 2] = 0.2
    robot.root_link_lin_vel_w[:, 0] = 0.27
    tick(120)
    assert sum(j.terms.values()).item() < 0
    assert j.posture_credit.item() == pytest.approx(0.6**3, abs=0.0001)
    j.xyz[:, 0] = 0.27
    tick(1)
    assert j.posture_credit.item() == 1 and j.terms["drift"].item() == 0


@pytest.mark.parametrize(
    "x,z,roll,pitch,spin",
    [
        (0.0, 0.2, 15, 12, 3),
        (0.0, 0.0, 15, 12, 3),
        (0.0, 0.5, 15, 12, 3),
        (0.3, 0.2, 6, 2, 1.5),
        (0.0, 0.8, 6, 2, 1.5),
    ],
)
def test_penalty_depends_on_request(simulation, x, z, roll, pitch, spin):
    j, robot, tick = simulation
    j.xyz[0] = torch.tensor([x, 0.0, z])
    robot.root_link_ang_vel_w[:, 2] = 0.7
    robot.projected_gravity_b[0] = torch.tensor([0.1, 0.2, -(0.95**0.5)])
    tick(100)
    assert j.roll_cost.item() == pytest.approx(0.04 * roll)
    assert j.pitch_cost.item() == pytest.approx(0.01 * pitch)
    assert j.terms["spin"].item() == pytest.approx(-spin / 2, abs=0.001)


def test_new_height_resets_posture_history_only():
    from steadybot.training.mjlab_pipeline.jump_skills import Skills

    previous = Skills()
    previous.level = 3
    previous.observe([95] * 7, [100] * 7)
    restored = Skills()
    restored.restore(vars(previous), True)
    assert restored.rates == [-1.0, -1.0, -1.0, 0.95, -1.0, 0.95, 0.95]
    assert restored.level == 3 and restored.streak == 0
    restored.restore(vars(previous), False)
    assert vars(restored) == vars(previous)


@pytest.mark.parametrize("axis", [0, 1])
def test_lean_cannot_earn_stance_or_hold_bonus(simulation, axis):
    j, robot, tick = simulation
    robot.root_link_pos_w[:, 2] = 0.2057
    j.xyz[:, 2] = 0.2
    j.old_height.fill_(0.151)
    for angle in (0, 2, 4, 5, 5.24, -5.24, 10):
        rad = np.deg2rad(angle)
        robot.projected_gravity_b[:, axis] = float(np.sin(rad))
        robot.projected_gravity_b[:, 2] = -float(np.cos(rad))
        tick(1)
        if abs(angle) <= 2:
            assert j.posture_credit.item() == pytest.approx(1)
        elif abs(angle) < 5:
            assert 0 < j.posture_credit.item() < 0.5
        else:
            assert j.posture_credit.item() == 0
            assert sum(j.terms.values()).item() < 0
    tick(100)
    assert not j.reached.item() and not j.success.item()
    j.xyz[:, 0] = 0.4
    tick(1)
    assert j.posture_credit.item() == 1


def test_unloaded_wheels_cannot_earn_stance(simulation):
    j, robot, tick = simulation
    robot.root_link_pos_w[:, 2] = 0.2
    j.xyz[:, 2] = 0.2
    tick(100, gap=0.01)
    assert j.posture_credit.item() == 0
    assert sum(j.terms.values()).item() <= 0


def test_mixed_curriculum_preserves_task_floors_and_requires_motion():
    from steadybot.training.mjlab_pipeline.jump_mix import MixedSkills, sample_task

    s = MixedSkills([15, 15, 15, 15, 5, 0, 10, 15, 10])
    for _ in range(2):
        s.observe([20, 20, 20, 0, 20, 20, 20], [20] * 7)
    assert s.level == 1
    sample = torch.full((100, 4), 0.5)
    sample[:, 0] = (torch.arange(100) + 0.5) / 100
    for level in range(1, 6):
        s.level = level
        weights = s.mix()
        task, xyz = sample_task(sample, weights, level)
        assert torch.bincount(task).tolist() == weights
        assert min(weights[:4]) >= 10 and weights[6:] == [10, 15, 10]
        assert weights[4] + weights[5] == min(5 * level, 20)
        assert (xyz[task >= 7, 2] == 0.2).all()
        assert (xyz[:, :2].norm(dim=1) <= 1).all()


def test_mixed_rewards_prefer_accurate_height_and_forward_motion():
    from steadybot.training.mjlab_pipeline.jump_mix import travel_score, height_score

    w = CFG["weights"]
    h = height_score(torch.tensor([0.0, 0.009, 0.03, 0.05]), w)
    assert h[0] == 1 and (h[:-1] > h[1:]).all()
    cmd = torch.tensor([[0.5, 0.0]]).expand(4, 2)
    vel = torch.tensor([[0.5, 0.0], [0.25, 0.0], [0.0, 0.0], [-0.5, 0.0]])
    reward, cost, _, ok = travel_score(cmd, vel, torch.full((4,), 2.0), w)
    net = reward - cost
    assert net[0] > net[1] > net[2] > net[3] and net[2] < 0
    assert ok.tolist() == [True, False, False, False]


def test_target_episodes_keep_commands_and_need_continuous_hold():
    model = NS(body=lambda _: NS(id=0), geom=lambda _: NS(id=0))
    ids = torch.arange(128)
    env = NS(
        num_envs=128,
        device="cpu",
        step_dt=0.02,
        max_episode_length=3250,
        sim=NS(mj_model=model),
        cfg=NS(seed=17),
        steadybot_episode_counters=torch.zeros_like(ids),
    )
    j = jump.Jump(env, CFG)
    j.reset(env, ids)
    m = j.mix
    goals = j.task >= 7
    assert goals.any() and (~goals).any()
    old = j.task.clone()
    j.ticks.fill_(1000)
    changed = j.refresh_z()
    assert torch.equal(changed, ~goals) and torch.equal(j.task[goals], old[goals])
    reach = j.task == 7
    assert reach.any() and (m.distance[reach] >= 1.5).all()
    cmd = m.target_command(m.offset, m.distance, torch.zeros_like(j.age), reach)
    assert cmd.norm(dim=1).max() <= 1
    m.distance.fill_(0.3)
    m.end = torch.full_like(j.age, 45)
    j.quiet = torch.ones_like(goals)
    fall = torch.zeros_like(goals)

    def tick():
        j.age += env.step_dt
        return m.targets(j, env.step_dt, fall, ~fall, j.age * 0)

    first = tick()
    assert (first[reach] > tick()[reach]).all()
    for _ in range(60):
        tick()
    j.quiet.zero_()
    tick()
    j.quiet.fill_(True)
    for _ in range(99):
        tick()
    assert not m.finished.any()
    tick()
    assert torch.equal(m.last_success, reach)
    fall.fill_(True)
    assert not tick().any() and not m.last_success.any()


def test_push_velocity_credit_is_bounded_and_requires_liftoff(simulation):
    j, _, tick = simulation
    tick(40)
    tick(1, 0.03)
    assert j.push_best.item() == pytest.approx(1.4)
    partial = j.terms["takeoff"].item() * 0.02
    assert partial == pytest.approx(0.875)
    assert partial < CFG["weights"]["miss"]
    tick(1, 0.03)
    assert j.terms["takeoff"].item() == 0
    tick(1, 0.05, 0.01)
    tick(1, 0.06, 0.02)
    assert j.terms["takeoff"].item() * 0.02 == pytest.approx(
        partial + CFG["weights"]["launch"]
    )


def test_assist_controller_progress_regress_and_save():
    from steadybot.training.mjlab_pipeline.jump_residual import AssistedSkills

    s = AssistedSkills(CFG["mix"]["percent"])
    assert s.mix() == [10, 10, 10, 10, 40, 0, 5, 10, 5]
    hits = [0] * 11
    hits[10], hits[5] = 96, 77
    s.observe(hits, [127] * 11)
    assert s.streak == 0
    s.observe(hits, [128] * 11)
    restored = AssistedSkills(s.weights)
    restored.restore(vars(s), False)
    for _ in range(7):
        restored.observe(hits, [128] * 11)
    assert restored.level == 5
    for _ in range(5):
        restored.observe(hits, [128] * 11)
    assert restored.mix() == [15, 15, 15, 15, 10, 10, 5, 10, 5]
    for _ in range(2):
        restored.observe([0] * 11, [128] * 11)
    assert restored.level == 4 and restored.mix()[4:6] == [30, 10]


def test_residual_actions_do_not_change_policy_sample_or_wheels():
    from steadybot.training.mjlab_pipeline.jump_residual import Guide

    j = NS(
        age=torch.zeros(4),
        ticks=torch.zeros(4, dtype=torch.long),
        xyz=torch.zeros(4, 3),
        phase=torch.tensor([0.0, 2.0, 2.0, 1.0]),
        cfg=CFG,
        level=1,
        vz=torch.zeros(4),
    )
    g = Guide(j)
    g.begin(j, j.phase > 0)
    j.level = 5
    g.begin(j, torch.tensor([False, False, True, False]))
    sample = torch.full((4, 8), 0.2)
    result = g.blend(j, sample.clone())
    assert (sample == 0.2).all()
    assert torch.equal(result[[0, 2]], sample[[0, 2]])
    assert torch.equal(result[:, [2, 3, 6, 7]], sample[:, [2, 3, 6, 7]])
    assert result[1, 0] < 0 and result[1, 1] == 1 and result.abs().max() <= 1
    assert g.level.tolist() == [0, 0, 4, 0]


def test_guided_crouch_timeout_and_recovery(simulation):
    from steadybot.training.mjlab_pipeline.jump_residual import Guide

    j, robot, tick = simulation
    j.guide = Guide(j)
    robot.root_link_pos_w[:, 2] = 0.2
    tick(47)
    assert j.phase.item() == 0 and j.guide.reason.item() == 1
    tick(22)
    robot.root_link_pos_w[:, 2] = 0.156
    tick(9)
    assert j.phase.item() == 2
    tick(1, 0.02, 0.01)
    tick(1, 0.05, 0.03)
    assert j.phase.item() == 3
    tick(1)
    assert j.phase.item() == 4
    tick(1)
    assert j.phase.item() == 5
    tick(18)
    assert j.landings.item() == 0
    robot.root_link_pos_w[:, 2] = 0.2
    tick(15)
    assert j.landings.item() == 1 and j.phase.item() == 0


@pytest.mark.parametrize("actor,width", [(True, 53), (False, 95)])
def test_residual_initial_outputs(actor, width):
    from steadybot.training.mjlab_pipeline.jump_residual import expand_inputs

    key = "embedding.0.weight" if actor else "mlp.0.weight"
    state = {key: torch.randn(128, width)}
    if not actor:
        for name in ("_mean", "_var", "_std"):
            state["obs_normalizer." + name] = torch.randn(1, width)
    obs = torch.randn(32, width)
    padded = torch.cat((obs[:, :-3], torch.randn(32, 12), obs[:, -3:]), 1)
    expanded = expand_inputs(state, actor)
    torch.testing.assert_close(
        obs @ state[key].T, padded @ expanded[key].T, atol=2e-5, rtol=1e-5
    )
    if not actor:
        assert (expanded["obs_normalizer._std"][:, -15:-3] == 1).all()


def test_residual_export_and_layout(tmp_path):
    import onnx
    from tensordict import TensorDict
    from steadybot.domain.motion import DEFAULT_MORPHOLOGY
    from steadybot.training.mjlab_pipeline.transformer import SpatialPursuitTransformer
    from steadybot.training.mjlab_pipeline.exporter import export_transformer_checkpoint
    from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
    from steadybot.training.mjlab_pipeline.robot import TORQUE_LIMITS_NM

    torch.manual_seed(42)
    model = SpatialPursuitTransformer(
        TensorDict({"actor": torch.zeros(1, 65)}, batch_size=[1]),
        {"actor": ["actor"]},
        "actor",
        8,
        hidden_dims=(128, 128),
        activation="tanh",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2},
    )
    profile = load_overlay(Path("modes/jump_mit/training.json"))["actuator"]["mit_mode"]
    infos = dict(
        morphology_hash=DEFAULT_MORPHOLOGY.schema_hash,
        geometry="center55-140",
        jump=CFG,
        mit_mode=profile,
        actuator_config=dict(torque_limits_nm=TORQUE_LIMITS_NM, dead_zone=0.02),
    )
    out = tmp_path / "jump.onnx"
    report = export_transformer_checkpoint(
        "Mjlab-FollowPoint-Flat-SteadyBot",
        tmp_path / "model.pt",
        out,
        {"actor_state_dict": model.state_dict(), "infos": infos},
        1234,
        "int8",
    )
    assert report["input_size"] == 65 and report["jump_assistance"] == 0
    assert report["observation_terms"][-2:] == (
        ("jump_phase_state", 12),
        ("travel_direction_xyz", 3),
    )
    assert report["parity_max_abs_error"] < 1e-5
    graph = onnx.load(out).graph
    assert any(
        n.op_type == "Constant"
        and n.attribute[0].t.data_type == onnx.TensorProto.INT8
        and len(n.attribute[0].t.dims) == 2
        for n in graph.node
    )


def test_residual_observation_resets_only_selected_worlds():
    from steadybot.training.mjlab_pipeline.jump_residual import Guide, features

    j = NS(
        age=torch.zeros(2),
        ticks=torch.zeros(2, dtype=torch.long),
        xyz=torch.zeros(2, 3),
        phase=torch.tensor([1.0, 5.0]),
        cfg=CFG,
        support=torch.tensor([[True, False], [True, True]]),
        vz=torch.tensor([0.11, -0.08]),
    )
    j.guide = Guide(j)
    j.guide.elapsed.fill_(1.5)
    j.guide.reset(torch.tensor([0]))
    q = torch.zeros(2, 8)
    q[1, 5] = -0.5
    term = NS(_entity=NS(data=NS(joint_pos=q)), _target_ids=torch.arange(7))
    data = features(NS(jump=j, action_manager=NS(get_term=lambda _: term)))
    assert data.shape == (2, 12)
    assert data[:, :6].argmax(1).tolist() == [1, 5]
    assert data[:, 6].tolist() == [0, 1]
    assert data[0, 7:9].tolist() == [1, 0]
    assert data[1, 10] > data[1, 11]


def test_pose_progress_independent_and_resume():
    from steadybot.training.mjlab_pipeline.jump_residual import AssistedSkills

    s = AssistedSkills(CFG["mix"]["percent"])
    old = {k: v for k, v in vars(s).items() if not k.startswith("pose_")}
    s.restore(old, False)
    assert s.pose_levels == [1, 1]

    def window(s, solo=0, n=128):
        s.observe([0] * 11 + [n, 0, solo, 0], [0] * 11 + [n, n, 16, 16])

    window(s)
    window(s, n=127)
    window(s)
    assert s.pose_levels == [1, 1]
    resumed = AssistedSkills(s.weights)
    resumed.restore(vars(s), False)
    for _ in range(7):
        window(resumed)
    assert resumed.pose_levels == [4, 1] and resumed.level == 1
    window(resumed, 16)
    window(resumed, 16)
    assert resumed.pose_levels == [5, 1]
    for _ in range(2):
        resumed.observe_poses([0, 128, 0, 16], [128, 128, 16, 16])
    assert resumed.pose_levels == [4, 2]


def test_pose_blend_lock_probes_and_return():
    from steadybot.training.mjlab_pipeline.jump_residual import Guide

    j = NS(
        cfg=CFG,
        age=torch.zeros(6),
        ticks=torch.zeros(6, dtype=torch.long),
        xyz=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0, 0, 0.5],
                [0, 0, 0.2],
                [0.4, 0, 0.5],
                [0, 0, 0],
                [0, 0, 0.8],
            ]
        ),
        slot_age=torch.full((6,), 0.6),
        old_height=torch.full((6,), 0.2),
        phase=torch.zeros(6),
        vz=torch.zeros(6),
        manual=False,
        skills=NS(pose_levels=[1, 2]),
        applied_slot=torch.zeros(6, dtype=torch.long),
        samples=torch.full((6, 2, 4), 0.7),
    )
    j.samples[4, 0, 2] = 0.04
    g = Guide(j)
    sample = torch.full((6, 8), 0.05)
    result = g.blend(j, sample.clone())
    assert result[0, 0] > 0 > result[0, 1] and result[1, 0] < 0 < result[1, 1]
    assert torch.equal(result[2:], sample[2:])
    assert torch.equal(result[:, [2, 3, 6, 7]], sample[:, [2, 3, 6, 7]])
    assert g.strength.tolist() == [1, 0.75, 0, 0, 0, 0]
    j.skills.pose_levels = [5, 5]
    assert torch.equal(result, g.blend(j, sample.clone()))
    j.old_height[:2] = torch.tensor([0.151, 0.242])
    j.xyz[:2, 2] = 0.2
    j.slot_age.fill_(0.28)
    g.blend(j, sample.clone())
    assert g.strength[:2].tolist() == pytest.approx([0.5, 0.375])
    j.slot_age.fill_(0.6)
    assert torch.equal(sample, g.blend(j, sample.clone()))
    j.xyz[:2, 2] = 0.5
    j.skills.pose_levels = [1, 1]
    g.off = True
    assert torch.equal(sample, g.blend(j, sample.clone()))
    g.reset(torch.tensor([0]))
    assert g.pose.kind[:2].tolist() == [0, 2]


def test_imitation_separates_pose_jump_and_motion():
    from steadybot.training.mjlab_pipeline.jump_imitation import losses

    mean = torch.zeros(4, 8, requires_grad=True)
    data = torch.zeros(4, 16)
    data[:, :4] = 0.3
    data[:, 4] = 0.04
    data[0, 5] = data[1, 6] = data[2, 7] = 1.0
    data[:, 8] = 0.151
    data[:, 9:] = 0.25
    limits = torch.deg2rad(torch.tensor([[30.0, 26.0] * 2, [20.0, 62.0] * 2]))
    values = losses(mean, data, limits, 0.14)
    assert (values > 0).all()
    # Vertical proxy acts only on knees and remains trainable in the dead zone.
    dy = torch.autograd.grad(values[1], mean, retain_graph=True)[0]
    assert dy.nonzero().tolist() == [[0, 1], [0, 5]]
    assert (dy[0, [1, 5]] > 0).all()
    values.sum().backward()
    assert not mean.grad[:2, [2, 3, 6, 7]].any()
    assert (mean.grad[2, :7] < 0).all() and not mean.grad[2, 7]
    assert not mean.grad[3].any()
    assert not losses(mean.detach(), data.zero_(), limits, 0.14).any()


def test_imitation_fades_but_keeps_reference():
    from steadybot.training.mjlab_pipeline.jump_imitation import assistance
    from steadybot.training.mjlab_pipeline.jump_residual import Guide

    cfg = CFG["imitation"]
    assert [assistance(cfg, n) for n in (0, 100, 450, 800, 999)] == [1, 1, 0.5, 0, 0]
    j = NS(
        cfg=CFG,
        age=torch.zeros(2),
        ticks=torch.zeros(2, dtype=torch.long),
        xyz=torch.tensor([[0.0, 0.0, 0.0], [0, 0, 0.8]]),
        slot_age=torch.ones(2),
        old_height=torch.full((2,), 0.2),
        phase=torch.tensor([0.0, 2.0]),
        vz=torch.zeros(2),
        manual=False,
        skills=NS(pose_levels=[1, 1]),
        applied_slot=torch.zeros(2, dtype=torch.long),
        samples=torch.full((2, 1, 4), 0.7),
    )
    g = Guide(j)
    sample = torch.full((2, 8), 0.05)
    full = g.blend(j, sample.clone())
    demo = g.demo.clone()
    assert demo[:, 4:7].tolist() == [[1, 0, 0], [0, 1, 0]]
    assert not torch.equal(full, sample)
    g.fade = 0.0
    assert torch.equal(g.blend(j, sample.clone()), sample)
    g.reset(torch.arange(2))
    assert torch.equal(g.demo, demo)


def test_common_preload_preserves_requested_z_and_xy():
    xyz = torch.tensor([[0.3, 0.1, z] for z in (0.2, 0.5, 0.51, 0.6, 0.8, 1.0)])
    j = NS(cfg=CFG, phase=torch.zeros(6), xyz=xyz.clone())
    env = NS(jump=j)
    for phase in (0, 1, 3, 4, 5):
        j.phase.fill_(phase)
        obs = jump.command(env, actor=True)
        assert torch.equal(obs[:, :2], xyz[:, :2])
        assert torch.equal(obs[:2], xyz[:2])
        assert (obs[2:, 2] == 0.6).all()
        assert torch.equal(jump.command(env), xyz)
    j.phase.fill_(2)
    assert torch.equal(jump.command(env, actor=True), xyz)
    j.cfg = {}
    j.phase.zero_()
    assert torch.equal(jump.command(env, actor=True), xyz)


def test_full_range_at_first_stage():
    from steadybot.training.mjlab_pipeline.jump_mix import sample_task

    sample = torch.tensor([[0.6, 0.0, 0.1, 0.2], [0.6, 1.0, 0.1, 0.2]])
    _, xyz = sample_task(sample, CFG["mix"]["percent"], 1, full_range=True)
    assert xyz[:, 2].tolist() == pytest.approx([0.51, 1.0])
