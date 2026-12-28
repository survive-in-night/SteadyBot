from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch

from steadybot.training.mjlab_pipeline.ditch import DECK, Ditch
from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program
from steadybot.training.mjlab_pipeline.terrain import N
from steadybot.training.mjlab_pipeline.universal import ground


def program(mode):
    return load_scenario_program(Path("modes/universal_c") / f"{mode}.json")


def test_stair_treads_are_physical_boxes_with_matching_surface_heights():
    model = compile_scene_spec(program("stairs")).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom_id = np.zeros(1, dtype=np.int32)
    for x, name, z in [(-.01, "near", .40), (.01, "step", .42), (.31, "step", .42), (.33, "far", .44)]:
        geom = model.geom(f"dsl_{name}_floor")
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
        assert geom.contype[0] and geom.conaffinity[0]
        distance = mujoco.mj_ray(model, data, np.array([x, 0., 1.]), np.array([0., 0., -1.]),
                                 None, True, -1, geom_id)
        assert geom_id[0] == geom.id
        assert 1. - distance == pytest.approx(z)


class Scene(dict):
    pass


def course(mode="stairs", n=128):
    u = program(mode).document["jump"]["universal"]
    cfg = dict(u["ditch"], fraction=u.get("mopd", {}).get("ditch_fraction", 1.))
    ids = {f"task_objects/dsl_{name}_floor": i for i, name in enumerate(("near", "step", "far"))}
    pos = torch.tensor([[-3., 0., .2], [.16, 0., .22], [3.05, 0., .2]]).repeat(n, 1, 1)
    sim = NS(mj_model=NS(geom=lambda name: NS(id=ids[name])), model=NS(geom_pos=pos),
             data=NS(geom_xpos=torch.zeros(n, 2, 3), subtree_com=torch.zeros(n, 1, 3)))
    scene = Scene(robot=NS(data=NS(heading_w=torch.zeros(n), root_link_lin_vel_w=torch.zeros(n, 3))))
    scene.env_origins = torch.zeros(n, 3)
    env = NS(scene=scene, sim=sim, step_dt=.02, device="cpu", num_envs=n, cfg=NS(seed=742),
             steadybot_episode_counters=torch.zeros(n), push_schedule=torch.zeros(n, 3))
    d = Ditch(env, cfg)
    env.jump = NS(ditch=d)
    d.spawn(env, torch.arange(n), torch.zeros(n, 3), torch.zeros(n, 4))
    return env, d


def test_joint_reserves_steps_without_contaminating_solo_ditch_probes_or_mix():
    env, d = course("joint", 16384)
    assert torch.equal(d.stairs.nonzero().flatten(), torch.arange(2458, 4096))
    assert d.stairs.sum() == round(.10 * env.num_envs)
    assert d.gap_count == 2458 and (~d.active).sum() == 12288
    assert not d.stairs[:128].any()
    geom = env.sim.model.geom_pos
    assert (geom[~d.stairs, d.step_id, 2] == -32.).all()
    assert (geom[~d.active, d.far_id, 2] == -32.).all()
    assert (geom[:128, d.far_id, 2] == DECK / 2).all()
    assert (geom[:128, d.far_id, 0] == 3.05).all()
    assert (geom[d.stairs, d.far_id, 0] == 3.32).all()
    assert (d.step_height[~d.stairs] == 0).all()
    assert d.step_height[d.stairs].std() > .001
    assert d.step_height[d.stairs].amin() >= .02 and d.step_height[d.stairs].amax() <= .04
    torch.testing.assert_close(geom[d.stairs, d.far_id, 2], .2 + 2 * d.step_height[d.stairs])
    torch.testing.assert_close(geom[d.stairs, d.step_id, 2], .2 + d.step_height[d.stairs])


@pytest.mark.parametrize("level", [0, 4, 8])
def test_joint_preview_replay_and_stairs_use_separate_draws(level):
    env, d = course("joint", 16384)
    d.restore(level, 0)
    ids = torch.arange(env.num_envs)
    draw = ((ids - d.probes + .5) / (d.gap_count - d.probes)).clamp(0, 1)
    levels = d.levels(ids, draw)
    gaps = levels[d.active & ~d.stairs]
    assert (gaps[:128] == level).all()
    assert (gaps > level).sum() == (round(.2 * len(gaps)) if level < 8 else 0)
    assert (gaps < level).sum() == (round(.2 * len(gaps)) if level > 0 else 0)
    assert gaps.max() == min(8, level + 1)
    assert (levels[d.stairs] == 0).all()
    d.spawn(env, ids, torch.zeros(len(ids), 3), torch.zeros(len(ids), 4))
    assert (d.heading[d.stairs] == 0).all() and (d.speed[d.stairs] == 1.5).all()
    assert (d.edge_distance[d.stairs] - 1.65).abs().max() <= .101
    before = d.width.clone()
    subset = torch.tensor([0, 172, 2457, 2458, 5000])
    d.spawn(env, subset, torch.zeros(len(subset), 3), torch.zeros(len(subset), 4))
    assert torch.equal(d.width, before)


def solo_report(d, update, wins):
    return dict(seed=742, trials=128, successes=wins, crossed=128, updates=update,
                width=d.cfg["widths_m"][d.level], level=d.level, assisted=False, deterministic=True)


def test_joint_only_consecutive_independent_stops_promote_across_resume():
    _, d = course("joint", 16384)
    d.resume({"ditch_state": (0, 2)})
    assert d.streak == 0
    assert d.observe_solo(solo_report(d, 12100, 64), 12100)
    for wins in [0, 128, 128]:
        d.result.zero_()
        d.result[:wins] = 1
        d.advance()
        assert d.streak == 1 and d.rate == .5 and d.level == 0
    assert d.training_rate == 1
    assert not d.observe_solo(solo_report(d, 12100, 128), 12100)
    d.observe_solo(solo_report(d, 12200, 63), 12200)
    assert d.streak == 0
    d.observe_solo(solo_report(d, 12300, 64), 12300)
    d.observe_solo(solo_report(d, 12500, 64), 12500)
    assert d.streak == 1 and d.level == 0
    _, resumed = course("joint", 16384)
    resumed.resume(dict(ditch_state=(d.level, d.streak), ditch_solo=d.last_solo))
    assert not resumed.observe_solo(solo_report(resumed, 12500, 128), 12500)
    resumed.observe_solo(solo_report(resumed, 12600, 64), 12600)
    assert resumed.level == 1 and resumed.streak == 0 and resumed.last_solo["width"] == .05
    assert resumed.target.item() == pytest.approx(.10)
    assert resumed.distance.item() == pytest.approx(1.95)
    assert (resumed.width[:128] == .05).all()  # No moving geometry mid-episode.


def test_joint_rejects_stale_incomplete_or_assisted_solo_results():
    _, d = course("joint", 16384)
    valid = solo_report(d, 12100, 128)
    with pytest.raises(ValueError):
        d.observe_solo(None, 12100)
    for key, value in (("seed", 42), ("width", .45), ("level", 1), ("assisted", True),
                       ("deterministic", False), ("successes", 129), ("trials", 127), ("updates", 12000)):
        with pytest.raises(ValueError):
            d.observe_solo({**valid, key: value}, 12100)
    assert d.last_solo is None and d.level == d.streak == 0


def test_joint_runner_commits_gate_before_other_evaluations(tmp_path, monkeypatch):
    import json
    from steadybot.training.mjlab_pipeline.runner import SteadyBotOnPolicyRunner

    env, d = course("joint", 16384)
    d.observe_solo(solo_report(d, 12100, 64), 12100)
    runner = SteadyBotOnPolicyRunner.__new__(SteadyBotOnPolicyRunner)
    runner._steadybot_training_env = NS(unwrapped=env)
    runner.jump = program("joint").document["jump"]
    runner.live_bridge = None
    runner.current_learning_iteration = 12199
    runner._jump_evaluations = {12200}
    path = tmp_path / "model_12199.pt"
    calls = []

    def run(args, **kwargs):
        domain = args[4]
        calls.append(domain)
        if domain == "course":
            (Path(args[6]) / "course.json").write_text(json.dumps(solo_report(d, 12200, 64)))
            return NS(returncode=0)
        assert json.loads(path.read_text())["ditch_state"] == [1, 0]
        return NS(returncode=1)

    monkeypatch.setattr("subprocess.run", run)
    runner._save_snapshot = lambda p, infos=None: Path(p).write_text(json.dumps(
        dict(ditch_state=(d.level, d.streak), ditch_solo=d.last_solo)))
    runner.save(str(path))
    runner.save(str(path))
    assert calls == ["course", "ditch"]
    assert json.loads(path.read_text())["ditch_solo"]["updates"] == 12200
    assert not path.with_suffix(".pt.tmp").exists()


def test_partial_reset_rises_are_local_to_each_world_and_each_wheel():
    env, d = course()
    env.ground_grid = torch.zeros(N * N)
    env.scene.env_origins[:, 0] = 4.
    d.restore(2, 0)
    d.spawn(env, torch.tensor([1]), torch.zeros(1, 3), torch.zeros(1, 4))
    xy = torch.tensor([[3.9, 0.], [4.1, 0.], [4.33, 0.]]).repeat(128, 1, 1)
    expected = torch.tensor([[.40, .42, .44], [.40, .44, .48]])
    torch.testing.assert_close(ground(env, xy)[:2], expected)
    torch.testing.assert_close(ground(env, xy[:, 1])[:2], expected[:, 1])
    assert d.speed[1] == 1.50
    assert 1.55 <= d.edge_distance[1] <= 1.75


def test_stair_height_schedule_survives_resume_and_leaves_existing_episodes_alone():
    env, d = course("joint", 16384)
    ids = d.stairs.nonzero().flatten()
    initial = d.step_height.clone()
    for update, expected in ((11776, .03), (11899, .03), (11900, .04), (12800, .10),
                             (13550, .15), (14000, .15)):
        d.schedule(update)
        assert d.rise_limit.item() == pytest.approx(expected)
        assert torch.equal(d.step_height, initial)
    assert d.level == 0
    d.spawn(env, ids, torch.zeros(len(ids), 3), torch.zeros(len(ids), 4))
    current = d.step_height[ids]
    assert current.min().item() == pytest.approx(.02)
    assert current.max().item() == pytest.approx(.15)
    assert .30 < (current < .149).float().mean() < .50
    assert torch.all(d.width[:128] == .05)
    torch.testing.assert_close(env.sim.model.geom_pos[ids, d.far_id, 2], .2 + 2 * current)
    d.restore(8, 0)
    d.schedule(11900)
    assert d.rise_limit.item() == pytest.approx(.04)


def test_full_staircase_local_ground_and_fixed_speed():
    env, d = course()
    env.ground_grid = torch.zeros(N * N)
    ids = torch.arange(env.num_envs)
    d.restore(len(d.widths) - 1, 0)
    d.spawn(env, ids, torch.zeros(len(ids), 3), torch.zeros(len(ids), 4))
    xy = torch.tensor([[-.05, 0], [.05, 0], [.34, 0]]).repeat(env.num_envs, 1, 1)
    torch.testing.assert_close(ground(env, xy)[0], torch.tensor([.40, .55, .70]))
    assert d.speed[0] / d.command_scale[0] == pytest.approx(.96)


def robot(n):
    z = torch.zeros(n)
    return NS(base=0, phase=z.clone(), wheels=[0, 1], departing=z.bool(), touchdown=z.bool(), age=z,
           left=~z.bool(), right=~z.bool(), vz=z, xy_speed=z.clone(), yaw_rate=z, tilt_cosine=z+1,
           success=z.bool(), terms={k: z.clone() for k in ("travel", "takeoff", "landing", "apex", "failure")})


def test_second_edge_rearms_once_on_tread_support_and_rejects_wall_launch():
    env, d = course()
    j = robot(env.num_envs)
    z = torch.zeros(env.num_envs)
    pos = env.sim.data.geom_xpos
    pos[:, :, 0] = .20
    j.left[0] = False
    d.paid.fill_(True)
    d.step(j, env, z.bool(), pos[:, :, 2], z.bool())
    assert not d.second_step[0] and d.paid[0]
    assert d.second_step[1] and not d.paid[1]
    assert d.edge_distance[1] == pytest.approx(.12)
    j.left[1:] = j.right[1:] = False
    j.departing[1:] = True
    j.wheel_contact = j.left | j.right
    j.wheel_contact[2] = True
    pos[:, :, 0] = .28
    d.confirmed[1:] = True
    d.step(j, env, z.bool(), pos[:, :, 2], z.bool())
    assert d.launch_distance[1] == pytest.approx(.04)
    assert d.paid[1] and not d.paid[2]
    j.left[1:] = j.right[1:] = True
    j.wheel_contact.fill_(True)
    j.departing.zero_()
    d.confirmed.zero_()
    d.step(j, env, z.bool(), pos[:, :, 2], z.bool())
    assert d.paid[1]
    d.spawn(env, torch.tensor([1]), torch.zeros(1, 3), torch.zeros(1, 4))
    assert not d.second_step[1] and not d.paid[1]


def test_ascent_requires_both_wheels_and_stop_but_does_not_award_flight_for_rolling():
    env, d = course()
    j = robot(env.num_envs)
    z = torch.zeros(env.num_envs)
    pos = env.sim.data.geom_xpos
    pos[:, :, 0] = -.12
    def step():
        return d.step(j, env, z.bool(), pos[:, :, 2], z.bool())
    assert not step().any()
    torch.testing.assert_close(d.edge_distance, z + .12)
    pos[:, :, 0] = .15
    assert not step().any() and not d.crossed.any()
    pos[:, 0, 0] = .36
    assert not step().any() and not d.crossed.any()
    pos[:, 1, 0] = .34
    j.xy_speed[0] = .5
    j.right[1] = False
    j.terms["takeoff"].fill_(1.)
    for _ in range(24):
        assert not step().any()
    done = step()
    assert not done[:2].any() and done[2:].all() and j.success[2:].all()
    for key in ("takeoff", "apex", "landing"):
        assert not j.terms[key].any()
    assert d.result[2:].eq(1.).all()
    d.result[:2] = 0
    d.advance()
    assert d.streak == 1


def test_joint_jump_earns_landing_only_after_top_contact_and_recovery():
    env, d = course("joint", 1024)
    stairs = d.stairs.nonzero().flatten()
    assert len(stairs) >= 3
    j = robot(env.num_envs)
    fall = torch.zeros_like(d.active)
    landed = torch.zeros_like(d.active)
    gap = torch.zeros(env.num_envs, 2)
    pos = env.sim.data.geom_xpos
    pos[:, :, 0] = -.03
    env.scene["robot"].data.root_link_lin_vel_w[:, 0] = d.speed
    j.left[stairs] = j.right[stairs] = False
    j.departing[stairs] = d.triggered[stairs] = True
    gap[stairs] = .025
    d.step(j, env, fall, gap, landed)
    j.departing.zero_()
    d.confirmed[stairs] = True
    d.step(j, env, fall, gap, landed)
    assert d.paid[stairs].all() and (d.pending_timing[stairs] > 0).all()
    d.confirmed.zero_()
    j.left[stairs] = j.right[stairs] = j.touchdown[stairs] = True
    j.phase[stairs] = 4
    gap.zero_()
    pos[stairs, :, 0] = .36
    pos[stairs[0], :, 0] = .12
    fall[stairs[1]] = True
    end = d.step(j, env, fall, gap, landed)
    assert torch.equal(end[stairs], fall[stairs])
    assert not d.settled[stairs].any() and not j.terms["landing"].any()
    j.touchdown.zero_()
    j.phase.zero_()
    landed[stairs] = True
    d.step(j, env, fall, gap, landed)
    assert not d.settled[stairs[:2]].any() and d.settled[stairs[2:]].all()
    assert not j.terms["landing"][stairs[:2]].any()
    assert (j.terms["landing"][stairs[2:]] > 0).all()
    assert not d.pending_timing[stairs[1:]].any()
    d.spawn(env, stairs[:3], torch.zeros(3, 3), torch.zeros(3, 4))
    for field in (d.settled, d.crossed, d.paid, d.hold, d.pending_timing, d.confirmed):
        assert not field[stairs[:3]].any()
