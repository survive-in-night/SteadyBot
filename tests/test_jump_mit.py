import json
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np
import pytest
import torch
import mjlab.tasks  # noqa: F401
from steadybot.training.mjlab_pipeline import jump, scenario_runtime
from steadybot.training.mjlab_pipeline.robot import get_steadybot_spec

CFG = json.loads(Path("modes/jump_mit/scenario.json").read_text())["jump"]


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


def test_repeat_after_stable_landing(monkeypatch):
    z = torch.zeros
    robot = NS(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.15356]]),
        heading_w=z(1),
        root_link_lin_vel_w=z(1, 3),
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
    j = jump.Jump(env, CFG)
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

    tick(40)
    assert j.phase.item() == 2 and j.wins.item() == 0
    tick(1, 0.02, 0.01)
    tick(1, 0.05, 0.03)
    tick(1, 0.1, 0.07)
    tick(1, 0.03, 0.01)
    tick(1)
    tick(14)
    assert j.wins.item() == 0 and j.attempts.item() == 1
    tick(1)
    assert j.wins.item() == 1
    tick(1)
    assert j.attempts.item() == 2
    tick(50, 0.04)
    assert j.wins.item() == 1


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
    j = jump.Jump(env, CFG)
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
