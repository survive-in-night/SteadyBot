from types import SimpleNamespace as NS
from pathlib import Path
import json
import os

import pytest
import torch

from steadybot.entrypoints import ditch_queue
from steadybot.training.mjlab_pipeline.ditch import Ditch
from steadybot.training.mjlab_pipeline.mopd import gaussian_kl, objective


def course():
    model = NS(geom=lambda name: NS(id=0))
    return Ditch(NS(sim=NS(mj_model=model), device="cpu", num_envs=128),
                 dict(widths_m=[.05,.10], approach_m=[.8,1.1], threshold=.8, windows=3, cue_m=.35))


def test_promotion_requires_consecutive_complete_windows():
    d = course()
    for wins in [103, 102, 103, 103]:
        d.result.zero_()
        d.result[:wins] = 1
        d.advance()
    assert d.level == 0
    d.result[:127] = 1
    d.advance()
    assert d.level == 0
    d.result[127] = 1
    d.advance()
    assert d.level == 1 and d.target.item() > .09 and d.distance.item() > 1
    assert (d.result == -1).all()


def test_both_wheels_must_clear_and_land():
    d = course()
    d.width.fill_(.05)
    z = torch.zeros(128)
    pos = torch.zeros(128, 2, 3)
    env = NS(step_dt=.02, sim=NS(data=NS(geom_xpos=pos)), scene=NS(env_origins=torch.zeros(128,3)))
    j = NS(wheels=[0,1], age=z, departing=z.bool(), touchdown=z.bool(), left=z.bool(), right=z.bool(),
           success=z.bool(), terms=dict(travel=z.clone(), failure=z.clone()), xyz=torch.zeros(128,3))
    d.command(j, z - .36)
    assert (j.xyz[:, 2] == .2).all()
    d.command(j, z - .34)
    assert (j.xyz[:, 2] == 1).all()
    pos[:,:,0] = -.03
    j.departing[1:] = True
    assert not d.step(j, env, z.bool(), pos[:,:,2], z.bool()).any()
    pos[:,:,0] = .08
    pos[1,1,0] = .02
    j.departing.zero_()
    j.touchdown[:] = True
    j.left[:] = True
    end = d.step(j, env, z.bool(), pos[:,:,2], z.bool())
    assert end[:2].all() and not end[2:].any()
    assert not j.success.any()
    j.touchdown.zero_()
    d.step(j, env, z.bool(), pos[:,:,2], ~z.bool())
    assert not j.success[:2].any() and j.success[2:].all()


def test_exact_mopd_kl_and_frozen_reference():
    student = (torch.randn(7, 8, requires_grad=True), torch.rand(7, 8) + .1)
    teacher = (torch.randn(7, 8, requires_grad=True), torch.rand(7, 8) + .1)
    from torch.distributions import Normal, kl_divergence
    expected = kl_divergence(Normal(*student), Normal(*teacher)).sum(-1)
    actual = gaussian_kl(student, teacher)
    torch.testing.assert_close(actual, expected)
    actual.mean().backward()
    assert teacher[0].grad is None
    assert torch.isfinite(student[0].grad).all()
    assert not gaussian_kl(student, student).any()


def test_handoff(monkeypatch, tmp_path):
    calls = []
    experiment = tmp_path / "runs"
    experiment.mkdir()
    mix = experiment / "mix" / "model_10999.pt"
    (tmp_path / "training.json").write_text("{}")
    (tmp_path / "model_12999.pt").write_bytes(b"cloned")
    for domain in ("mix", "ditch"):
        (tmp_path / f"{domain}.pt").touch()
    def train(folder, profile, config, count, source):
        if profile == "mopd":
            assert source.parent.parent == experiment
            assert source.read_bytes() == b"cloned"
            assert source != Path(os.environ["STEADYBOT_TEACHER_DITCH"])
        calls.append((profile,count,source.name))
        return folder / profile
    q = ditch_queue.queue
    monkeypatch.setattr(ditch_queue, "prepare_student", lambda *args: None)
    monkeypatch.setenv("STEADYBOT_BC_DATA", "")
    monkeypatch.setattr(q, "train", train)
    monkeypatch.setattr(q, "release_viewer", lambda path: None)
    monkeypatch.setattr(q, "check_checkpoint", lambda path, step: None)
    for name in ("MIX","DITCH"):
        monkeypatch.setenv("STEADYBOT_TEACHER_" + name, "")
    ditch_queue.continue_training(mix, tmp_path)
    assert calls == [("ditch",2000,"model_10999.pt"),("mopd",1000,"model_12999.pt")]
    assert Path(os.environ["STEADYBOT_TEACHER_MIX"]).name == "model_10999.pt"
    assert Path(os.environ["STEADYBOT_TEACHER_DITCH"]).name == "model_12999.pt"
    calls.clear()
    ditch_queue.continue_training(mix, tmp_path, Path("model_11150.pt"))
    assert calls == [("ditch",1849,"model_11150.pt"),("mopd",1000,"model_12999.pt")]
    student = experiment / "best" / "model_13099.pt"
    student.parent.mkdir()
    student.write_bytes(b"cloned")
    ditch_queue.distill(mix, experiment / "ditch" / "model_12999.pt", tmp_path,
                        prepared=True, resume=student)
    assert calls[-1] == ("mopd", 900, "model_13099.pt")
    assert Path(os.environ["STEADYBOT_TEACHER_MIX"]).name == "model_10999.pt"


def test_ditch_help_is_loaded_only_and_fades():
    d = Ditch(NS(sim=NS(mj_model=NS(geom=lambda name: NS(id=0))), device="cpu", num_envs=256),
              dict(course().cfg, assist=dict(hip=-.256, knee=.16, fade_from=11450, off=12500)))
    g = NS(slots=[0,1,4,5], bounds=torch.ones(2,4), command=torch.zeros(256,4),
           demo=torch.zeros(256,8), strength=torch.zeros(256))
    j = NS(phase=torch.full((256,),2.), support=torch.ones(256,2,dtype=torch.bool))
    j.phase[129] = 3
    j.support[130,0] = False
    for update, scale in [(None,0.), (11151,1.), (11975,.5), (12500,0.)]:
        if update is not None:
            d.schedule(update)
        action = torch.zeros(256,8)
        d.help_push(j, action, g)
        assert not action[:128].any() and not action[129:132].any()
        assert not action[:,2::4].any() and not action[:,3::4].any()
        torch.testing.assert_close(action[128,g.slots], d.bias*scale)
        assert g.demo[128,5] == -scale


def test_flight_reward_excludes_leg_extension_and_failed_landings():
    d = course()
    d.cfg.update(speed=1.2, flight=dict(approach_weight=5, speed_weight=4, thrust_weight=4, clearance_weight=6,
                                      rise_weight=5, clearance_m=.08, rise_m=.06, vz_m_s=1.1))
    z = torch.zeros(128)
    com = torch.full((128,1,3),.65)
    env = NS(step_dt=.02, sim=NS(data=NS(subtree_com=com)),
             scene={"robot": NS(data=NS(root_link_lin_vel_w=torch.full((128,3),1.2)))})
    j = NS(base=0, departing=~z.bool(), vz=z+1.1, left=z.bool(), right=z.bool(),
           terms=dict(takeoff=z.clone(), apex=z.clone(), travel=z.clone()))
    d.launched.fill_(True)
    d.confirmed = z.bool()
    gap = torch.full((128,2),.08)
    d.flight_reward(j,env,gap,z.bool(),z.bool(),z)
    assert not d.rise.any() and not j.terms["apex"].any()
    j.departing.zero_()
    d.confirmed.fill_(True)
    com.add_(.06)
    d.flight_reward(j,env,gap,z.bool(),z.bool(),z)
    d.crossed.fill_(True)
    won = z.bool()
    won[0] = True
    d.flight_reward(j,env,gap,~won,won,z)
    torch.testing.assert_close(j.terms["apex"]*.02, won.float()*11)
    torch.testing.assert_close(j.terms["takeoff"]*.02,z+8)


@pytest.mark.parametrize("mode", ["ditch", "mopd"])
def test_fast_approach_cue_and_latch(mode):
    d = course()
    modes = Path(__file__).resolve().parents[1] / "modes" / "universal_c"
    d.cfg.update(json.loads((modes / f"{mode}.json").read_text())["jump"]["universal"]["ditch"])
    j = NS(xyz=torch.zeros(128,3), speed_avg=torch.ones(128))
    j.speed_avg[1] = 2.
    d.prev_speed.copy_(j.speed_avg)
    d.command(j, torch.full((128,),-.71))
    assert not d.triggered.any()
    d.command(j, torch.full((128,),-.69))
    assert not d.triggered[0] and d.triggered[1]
    torch.testing.assert_close(d.cue[0],torch.tensor(.38))
    torch.testing.assert_close(d.cue[1],torch.tensor(.70))
    j.speed_avg.zero_()
    d.command(j,torch.full((128,),-.5))
    assert j.xyz[1,2] == 1.


@pytest.mark.parametrize("mode", ["ditch", "mopd"])
def test_replay_and_accelerating_cue(mode):
    path = Path(__file__).resolve().parents[1] / "modes" / "universal_c" / f"{mode}.json"
    u = json.loads(path.read_text())["jump"]["universal"]
    cfg = dict(u["ditch"], fraction=u.get("mopd", {}).get("ditch_fraction", 1.))
    env = NS(sim=NS(mj_model=NS(geom=lambda name: NS(id=0))), device="cpu", num_envs=16384)
    d = Ditch(env, cfg)
    ids = torch.arange(env.num_envs)
    draw = ((ids - d.probes + .5) / (d.count - d.probes)).clamp(0, 1)
    assert not d.levels(ids, draw).any()
    d.restore(5, 0)
    for level in range(6, 9):
        for _ in range(3):
            d.result[:128] = 1.
            d.advance()
        assert d.level == level
    levels = d.levels(ids, draw)
    assert (levels[:128] == 8).all() and (levels[d.count:] == 8).all()
    assert abs((levels < 8).sum().item() - .2 * d.count) < 1
    assert (levels.bincount()[:8] > 0).all()
    assert d.target.item() == pytest.approx(.45)
    j = NS(xyz=torch.zeros(env.num_envs,3), speed_avg=torch.full_like(d.width,2.))
    d.prev_speed.fill_(2.)
    d.prev_speed[0] = 1.8
    d.command(j, torch.full_like(d.width, -.73))
    assert d.triggered[0] and not d.triggered[1]
    assert d.cue[0].item() == pytest.approx(.75)
    j.speed_avg.zero_()
    d.command(j, torch.full_like(d.width, -.73))
    assert d.triggered[0] and d.cue[0].item() == pytest.approx(.75)


def test_edge_grace_and_stop():
    d = course()
    d.cfg.update(json.loads(Path("modes/universal_c/mopd.json").read_text())["jump"]["universal"]["ditch"])
    d.width.fill_(.45)
    d.launched.fill_(True)
    z = torch.zeros(128)
    pos = torch.zeros(128, 2, 3)
    pos[:, :, 0] = .422
    class Scene(dict):
        env_origins = torch.zeros(128, 3)
    env = NS(step_dt=.02, sim=NS(data=NS(geom_xpos=pos)), scene=Scene(robot=NS(data=NS(heading_w=z))))
    j = NS(wheels=[0,1], age=z+2, departing=z.bool(), touchdown=~z.bool(), left=~z.bool(), right=~z.bool(),
           success=z.bool(), terms=dict(travel=z.clone(), failure=z.clone()), xyz=torch.zeros(128,3),
           vz=z, speed_avg=z, tilt_cosine=z+1, yaw_rate=z.clone(), xy_speed=z+2)
    gap = pos[:,:,2] - .005
    fall = z.bool()
    fall[1] = True
    gap[2] = -.041
    d.launched[3] = False
    end = d.step(j, env, fall, gap, z.bool())
    assert end[:4].tolist() == [False, True, True, True]
    j.touchdown.zero_()
    j.age += .02
    pos[0,:,0] = .46
    assert not d.step(j, env, fall, gap, z.bool())[0] and d.crossed[0]
    j.age += .30
    end = d.step(j, env, fall, gap, ~z.bool())
    assert not end[0] and end[4] and not j.success.any()
    d.command(j, z+.5, z+torch.pi/2)
    assert j.xyz[0].tolist() == pytest.approx([0.,0.,.2])
    assert j.xyz[4].tolist() == pytest.approx([0.,-2.,1.], abs=1e-6)
    j.xy_speed.zero_()
    for _ in range(24):
        assert not d.step(j, env, fall, gap, z.bool())[0]
    assert d.step(j, env, fall, gap, z.bool())[0] and j.success[0]


def test_mopd_uses_rewards_only_in_ditch_and_releases_teacher():
    mean = torch.zeros(4, 8, requires_grad=True)
    clipped = torch.ones(4, requires_grad=True)
    demo = torch.ones(4, 18)
    demo[:, 0] = torch.tensor([0., 1., 1., 0.])
    demo[:, 1] = torch.tensor([0., 0., 1., 0.])
    demo[3, 10:] = float("nan")
    current = (mean, torch.ones_like(mean))
    objective(current, current, demo, clipped, trust=1., ppo_weight=.1).backward()
    assert (mean.grad[:2] < 0).all() and not mean.grad[2:].any()
    torch.testing.assert_close(clipped.grad, demo[:, 0] * .025)


def test_mopd_trust_restores_previous_policy_even_without_teacher():
    mean = torch.ones(2, 8, requires_grad=True)
    std = torch.ones_like(mean)
    demo = torch.ones(2,18)
    loss = objective((mean, std), (torch.zeros_like(mean), std), demo,
                     torch.zeros(2), trust=1., ppo_weight=.1)
    loss.backward()
    torch.testing.assert_close(mean.grad, torch.full_like(mean, .5))


def test_random_heading_reset_is_local_to_ditch_worlds():
    d = course()
    d.cfg.update(yaw_range_deg=180, speed=2.)
    d.active[-1] = False
    ids = torch.arange(128)
    env = NS(device="cpu", cfg=NS(seed=742), steadybot_episode_counters=ids * 0,
             sim=NS(model=NS(geom_pos=torch.zeros(128, 1, 3))),
             scene=NS(env_origins=torch.zeros(128, 3)), push_schedule=torch.zeros(128, 3))
    pos, quat = torch.ones(128, 3), torch.ones(128, 4)
    d.hold.fill_(.25)
    d.edge_until.fill_(2.)
    d.spawn(env, ids, pos, quat)
    assert not d.hold.any() and not d.edge_until.any()
    assert d.heading.min() < -2.9 and d.heading.max() > 2.9
    torch.testing.assert_close(2 * torch.atan2(quat[:-1,3], quat[:-1,0]), d.heading[:-1])
    j = NS(xyz=torch.ones(128,3))
    d.drive(j, ids, d.heading)
    x,y = j.xyz[:-1,:2].unbind(1)
    yaw = d.heading[:-1]
    torch.testing.assert_close(x*yaw.cos() - y*yaw.sin(), torch.full_like(x, 2.))
    assert (j.xyz[-1] == 1).all() and (quat[-1] == 1).all() and (pos[-1] == 1).all()


def test_mopd_minibatch_pairs_both_domains_with_their_own_memory():
    from steadybot.training.mjlab_pipeline.ppo_replay import world_batches
    ids = torch.arange(16).expand(3, -1)
    storage = NS(num_envs=16, observations=ids, actions=ids, values=ids, advantages=ids,
                 returns=ids, actions_log_prob=ids, distribution_params=(ids,), dones=ids)
    for i, batch in enumerate(world_batches(storage, ids, 4, 2, interleave=True)):
        expected = ids[:, i % 4::4]
        assert (batch.actions[0] < 4).sum() == 1
        assert torch.equal(batch.actions, expected) and torch.equal(batch.context, expected)
        assert torch.equal(batch.old_distribution_params[0], expected)


def test_mopd_backward_with_inference_rollout_and_cuda_graph_inputs():
    with torch.inference_mode():
        old = (torch.zeros(2, 8), torch.full((2, 8), .07))
        demo = torch.ones(2, 18)
        demo[:, 1] = 0.
    current = (torch.randn(2, 8, requires_grad=True), torch.full((2, 8), .08, requires_grad=True))
    clipped = torch.ones(2, requires_grad=True)
    objective(current, old, demo, clipped, trust=1., ppo_weight=.1).backward()
    assert all(torch.isfinite(t.grad).all() for t in (*current, clipped))


def test_mopd_averages_reused_grad_buffers_and_clears_window():
    from steadybot.training.mjlab_pipeline.mopd import GradientWindow
    param = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([param], lr=.1)
    window = GradientWindow(opt)
    param.grad = buf = torch.zeros_like(param)
    for value in (1., 3.):
        buf.fill_(value)
        window.add()
    assert window.count == 2 and (param == 1).all()
    window.apply()
    torch.testing.assert_close(param, torch.full_like(param, .8))
    assert param.grad is buf and window.count == 0
    buf.fill_(-1.)
    window.add()
    window.apply()
    torch.testing.assert_close(param, torch.full_like(param, .9))

def test_bc_only_keeps_successful_prefix(tmp_path):
    from steadybot.training.mjlab_pipeline.demonstrations import Recorder
    recorder = Recorder("actor", tmp_path / "demo.pt")
    for t in range(3):
        recorder.record({"actor": torch.full((2, 60), float(t))}, torch.ones(2, 8),
                        torch.tensor([2, 1]), torch.tensor([t < 2, True]))
    recorder.save(torch.tensor([9, 0]), torch.tensor([True, False]))
    [(skill, frames)] = torch.load(recorder.path, weights_only=True)
    assert skill == 9 and frames.shape == (2, 69)
    assert frames[:, 0].tolist() == [0, 1]
    assert (frames[:, 68] == 2).all()


def test_bc_disjoint_trajectories_and_balanced_batches(tmp_path):
    from steadybot.training.mjlab_pipeline.sequence_bc import Sequences
    for name, skill in (("mix", 0), ("ditch", 9)):
        torch.save([(skill, torch.full((120, 69), float(10 * skill + i)))
                    for i in range(8)], tmp_path / f"{name}.pt")
    for validation in (True, False):
        batch, past = Sequences(tmp_path, validation=validation).batch("cpu", worlds=8)
        row = batch[past:, :, 0]
        assert row.shape == (96, 8)
        assert ((row >= 90).sum(1) == 2).all()
        assert ((row % 10 == 0) == validation).all()
        assert (batch[past:, :, -1] == 1).all()


def test_mopd_domain_guard_and_adaptive_lr():
    from steadybot.training.mjlab_pipeline.mopd import adapt_scale, domain_stats, domain_means
    cfg = json.loads(Path("modes/universal_c/mopd.json").read_text())["jump"]["universal"]["mopd"]
    rows = domain_stats(torch.tensor([.002, .004, .016]), torch.tensor([0, 0, 1]))
    rows += domain_stats(torch.tensor([.006]), torch.tensor([0]))
    assert domain_means(rows).tolist() == pytest.approx([.004, .016])
    assert adapt_scale(cfg, 1., .016, .008, True) == .8
    assert adapt_scale(cfg, 1., .008, .008, False) == 1.
    assert adapt_scale(cfg, 1., .003, .008, False) == 1.1
    assert adapt_scale(cfg, .125, float("nan"), .008, True) == .125
    assert adapt_scale(cfg, 1.25, 0., .008, False) == 1.25


def test_mopd_priority_and_best(tmp_path):
    from steadybot.training.mjlab_pipeline.sequence_bc import Sequences
    from steadybot.training.mjlab_pipeline.mopd import save_best
    for name, ids in (("mix", [0, 1, 7]), ("ditch", [9])):
        torch.save([(skill, torch.ones(3, 69)) for skill in ids], tmp_path / f"{name}.pt")
    assert Sequences(tmp_path, priority={"1": 2, "7": 3}).mix == [0, 1, 1, 7, 7, 7]
    output = tmp_path / "eval"
    output.mkdir()
    for name in ("ditch", "stop"):
        (output / f"{name}.json").write_text(json.dumps(dict(successes=64, trials=128)))
    (output / "probe.json").write_text(json.dumps({
        side: dict(stood=64, trials=128) for side in ("supine", "prone")
    }))
    for i, success in enumerate((.1, .6, .3)):
        path = tmp_path / f"model_{i}.pt"
        path.write_text(str(i))
        (output / f"universal_{i}.json").write_text(json.dumps(dict(success=dict(stand=success))))
        save_best(path, output, i)
    assert (tmp_path / "best_mopd.pt").read_text() == "1"
    assert json.loads((tmp_path / "best_mopd.json").read_text())["updates"] == 1


def test_rehearsal_refreshes_int8_rollout_cache_after_optimizer_step():
    from steadybot.training.mjlab_pipeline.precision import PolicyLinear
    layer = PolicyLinear(16, 8)
    layer.cached_version = None
    layer.pad_out = 0
    with torch.inference_mode():
        layer.refresh_int8()
        buffers = (layer.cached_weight.data_ptr(), layer.cached_scale.data_ptr())
        old = layer.cached_scale.clone()
    with torch.no_grad():
        layer.weight.mul_(2)
        layer.refresh_int8()
    assert buffers == (layer.cached_weight.data_ptr(), layer.cached_scale.data_ptr())
    torch.testing.assert_close(layer.cached_scale, 2 * old)

def test_guard_projects_int8_flip_without_losing_other_updates():
    from steadybot.training.mjlab_pipeline.mopd import GradientWindow, StepGuard
    layer = torch.nn.Linear(3, 1, bias=False)
    layer.quantized = True
    p = layer.weight
    p.data.copy_(torch.tensor([[127., .4999, .1]]))
    opt = torch.optim.SGD(layer.parameters(), lr=.01)
    guard = StepGuard(layer, .012, 2)
    window = GradientWindow(opt)
    p.grad = torch.tensor([[0., -1., -1.]])
    window.add()
    assert guard.apply(window, lambda: float(p[0, 1].round()) * .028)
    assert guard.raw_peak == pytest.approx(.028)
    assert guard.projected == 1 and not guard.rejected
    assert p[0, 1].item() < .5
    assert p[0, 2].item() == pytest.approx(.11)


def test_guard_rolls_back_adam_and_recovers_after_one_bad_window():
    from steadybot.training.mjlab_pipeline.mopd import GradientWindow, StepGuard
    layer = torch.nn.Linear(1, 1, bias=False)
    p = layer.weight
    opt = torch.optim.Adam(layer.parameters(), lr=.01)
    guard = StepGuard(layer, .012, 2)
    window = GradientWindow(opt)
    def step(kl):
        p.grad = torch.ones_like(p)
        window.add()
        return guard.apply(window, lambda: kl)
    before = p.detach().clone()
    assert not step(float("nan")) and not guard.stopped
    assert not opt.state and torch.equal(p, before)
    assert step(.002)
    before = p.detach().clone()
    saved = {k: v.clone() for k, v in opt.state[p].items()}
    assert not step(.013) and not guard.stopped
    assert torch.equal(before, p)
    assert all(torch.equal(value, opt.state[p][key]) for key, value in saved.items())
    assert not step(.020) and guard.stopped


def test_replay_preserves_all_skills_and_takeoff(tmp_path):
    from steadybot.training.mjlab_pipeline.sequence_bc import Sequences
    for name, ids in (("mix", [0, 1, 3, 4, 5, 7]), ("ditch", [9]), ("recovery", [10, 11])):
        rows = []
        for skill in ids:
            row = torch.zeros(350, 69)
            row[:, 0] = skill
            row[:, 1] = torch.arange(len(row))
            row[202, 68] = 2
            rows.append((skill, row))
        torch.save(rows, tmp_path / f"{name}.pt")
    replay = Sequences(tmp_path, priority={"7": 5}, ditch_fraction=.4, focus_takeoff=True)
    data, past = replay.batch("cpu", worlds=20)
    assert (data[past, :, 0] == 9).sum() == 8
    assert (data[past+48, :4, 68] == 2).all()
    assert set(data[past, 8:, 0].tolist()) == {0, 1, 3, 4, 5, 7, 10, 11}
    replay.ditch_fraction = .25
    replay.extra_reach = 5
    replay.reach_hold_steps = 100
    data, past = replay.batch("cpu", worlds=20)
    tasks = data[past, :, 0]
    assert (tasks == 9).sum() == 5 and (tasks[-5:] == 7).all()
    assert data[past, -5:, 1].tolist() == [202, 254, 202, 254, 202]
    assert set(tasks[5:13].tolist()) == {0, 1, 3, 4, 5, 7, 10, 11}


def test_mopd_priority_scales_only_valid_teacher_gradient():
    means = torch.ones(3, 8, requires_grad=True)
    demo = torch.zeros(3, 19)
    demo[:, 10:18] = 1.
    demo[:, 18] = torch.tensor([1., 2., 2.])
    demo[2, 1] = 1
    dist = (means, torch.ones_like(means))
    objective(dist, dist, demo, torch.zeros(3), trust=1., ppo_weight=.1).backward()
    torch.testing.assert_close(means.grad[1], 2 * means.grad[0])
    assert not means.grad[2].any()


def test_joint_ppo_keeps_both_reward_gradients():
    dist = torch.zeros(2, 8), torch.ones(2, 8)
    demo = torch.zeros(2, 19)
    demo[:, 10:18] = 1
    demo[1, 0:2] = 1  # Turning ditch world, teacher masked.
    clipped = torch.tensor([.1, .2], requires_grad=True)
    objective(dist, dist, demo, clipped, trust=1., ppo_weight=1.,
              legacy_ppo_weight=.5).backward()
    torch.testing.assert_close(clipped.grad, torch.tensor([.25, .5]))


def test_joint_uses_mix_student_and_original_budget(tmp_path, monkeypatch):
    source = tmp_path / "model_10999.pt"
    ditch = tmp_path / "model_12999.pt"
    for domain in ("mix", "ditch"):
        (tmp_path / f"{domain}.pt").touch()
    for key in ("TEACHER_DITCH", "TEACHER_MIX", "BC_DATA"):
        monkeypatch.setenv("STEADYBOT_" + key, "")
    calls = []
    def train(folder, profile, config, count, student):
        calls.append((profile, config, count, student))
        return folder
    monkeypatch.setattr(ditch_queue.queue, "train", train)
    monkeypatch.setattr(ditch_queue.queue, "check_checkpoint", lambda *args: None)
    ditch_queue.joint_training(source, ditch, tmp_path)
    assert calls == [("joint", "joint_training.json", 3000, source)]
    assert Path(os.environ["STEADYBOT_TEACHER_DITCH"]) == ditch
    with pytest.raises(ValueError):
        ditch_queue.joint_training(source, ditch, tmp_path, ditch)


def test_joint_uses_progressive_heading_and_independent_worlds():
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    u = load_scenario_program(Path("modes/universal_c/joint.json")).document["jump"]["universal"]
    assert u["mopd"]["joint_ppo"] and u["mopd"]["legacy_ppo_weight"] > 0
    cfg = dict(u["ditch"], fraction=u["mopd"]["ditch_fraction"])
    model = NS(geom=lambda name: NS(id=0))
    d = Ditch(NS(sim=NS(mj_model=model), device="cpu", num_envs=16384), cfg)
    assert d.active.sum() == 4096 and d.probes == 128
    assert d.yaw_limits[0] == 0 and d.yaw_limits[-1] == 180
    assert (d.yaw_limits.diff() >= 0).all()
    assert d.cfg["stop"]["hold_s"] == .5 and d.cfg["edge"]["seconds"] == .3
    assert d.cfg["widths_m"][0] == .05 and d.cfg["widths_m"][-1] == .45


def test_joint_adds_reach_worlds_without_touching_ditch_recovery_or_random_pool():
    from steadybot.training.mjlab_pipeline.jump_mix import jump_groups, reserve_joint_reach, sample_task
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    cfg = load_scenario_program(Path("modes/universal_c/joint.json")).document["jump"]
    u, weights = cfg["universal"], cfg["mix"]["percent"]
    up = u["get_up"]
    ids = torch.arange(16384)
    groups = jump_groups(ids, len(ids), weights, up["jump_fraction"], True, up["world_fraction"])
    original = groups.clone()
    reserve_joint_reach(groups, 4096, u["mopd"]["reserve_reach_fraction_of_mix"])
    fixed = groups == 7
    assert fixed.sum() == 1229 and not fixed[:4096].any()
    assert torch.equal(groups[~fixed], original[~fixed])
    assert ((original[fixed] == 4) | (original[fixed] == 5)).all()
    for ordinary in (False, True):
        task, xyz = sample_task(torch.rand(len(ids), 4), weights, 3, ordinary, groups=groups)
        assert (task[fixed] == 7).all() and (xyz[fixed, 2] == .2).all()
    with pytest.raises(ValueError):
        reserve_joint_reach(groups, 4096, 1.)


def test_joint_pays_landing_once_and_still_requires_stop():
    d = course()
    d.cfg.update(stop=dict(speed=.2, yaw_rate=.4, turn_weight=0., brake_weight=0.,
                           hold_weight=0., motion_cost=0., hold_s=.5), landing_bonus=6.)
    d.crossed.fill_(True)
    z = torch.zeros(128)
    env = NS(step_dt=.02, scene={"robot": NS(data=NS(heading_w=z))})
    j = NS(left=~z.bool(), right=~z.bool(), xy_speed=z+1, yaw_rate=z,
           vz=z, tilt_cosine=z+1, terms=dict(travel=z.clone()))
    assert not d.stop_reward(j, env, ~z.bool(), ~z.bool()).any()
    torch.testing.assert_close(j.terms["travel"]*.02, z+6)
    assert not d.stop_reward(j, env, ~z.bool(), ~z.bool()).any()
    assert not j.terms["travel"].any()


def joint_course():
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    u = load_scenario_program(Path("modes/universal_c/joint.json")).document["jump"]["universal"]
    env = NS(device="cpu", num_envs=1024, cfg=NS(seed=742), steadybot_episode_counters=torch.zeros(1024),
             sim=NS(mj_model=NS(geom=lambda name: NS(id=0)), model=NS(geom_pos=torch.zeros(1024, 1, 3))),
             scene=NS(env_origins=torch.zeros(1024, 3)), push_schedule=torch.zeros(1024, 3))
    return env, Ditch(env, dict(u["ditch"], fraction=.75))


def test_joint_residual_preserves_steering_and_excludes_other_domains_and_probes():
    env, d = joint_course()
    n = env.num_envs
    ids = torch.arange(n)
    d.spawn(env, ids, torch.zeros(n, 3), torch.zeros(n, 4))
    d.schedule(d.assist["fade_from"])
    d.both_loaded.fill_(True)
    d.triggered.fill_(True)
    g = NS(slots=[0, 1, 4, 5], bounds=torch.ones(2, 4), command=torch.zeros(n, 4),
           demo=torch.ones(n, 8), strength=torch.zeros(n))
    j = NS(phase=torch.full((n,), 2.), xyz=torch.full((n, 3), 2.),
           support=torch.ones(n, 2, dtype=torch.bool))
    raw = torch.zeros(n, 8)
    raw[:, 2] = .15
    raw[:, 6] = -.12
    raw[129, 2] = .999
    j.phase[130] = 1
    d.approach_vx[132] = 2.
    d.both_loaded[133] = False
    d.crossed[134] = True
    j.phase[136] = 3
    j.xyz[137, 0] = 0.
    d.triggered[138] = False
    d.launched[140] = True
    action = raw.clone()
    d.help_push(j, action, g)
    assert not d.guided[:128].any() and not d.guided[d.stairs | ~d.active].any()
    assert not d.guided[131] and d.guided[128]
    torch.testing.assert_close(action[~d.guided], raw[~d.guided])
    inactive = [133, 134, 136, 137, 138, 140]
    torch.testing.assert_close(action[inactive], raw[inactive])
    torch.testing.assert_close(action[:, 2] - action[:, 6], raw[:, 2] - raw[:, 6])
    assert action.max() <= 1. and d.wheel_delta[132] == 0.
    assert d.wheel_delta[130] == d.assist["wheel"] and not action[130, g.slots].any()
    torch.testing.assert_close(action[128, g.slots], d.bias)
    assert (g.demo == 1).all()
    for update, scale in [((d.assist["fade_from"] + d.assist["off"]) // 2, .5), (d.assist["off"], 0.)]:
        d.schedule(update)
        scaled = raw.clone()
        d.help_push(j, scaled, g)
        torch.testing.assert_close(scaled[128] - raw[128], (action[128] - raw[128]) * scale)
    d.schedule(d.assist["fade_from"])
    d.spawn(env, ids[:130], torch.zeros(130, 3), torch.zeros(130, 4))
    assert not d.both_loaded[128] and not d.wheel_delta[128]


def test_joint_targets_two_metres_per_second_on_every_gap_and_preserves_stair_command():
    from steadybot.training.mjlab_pipeline.jump import policy_command
    env, d = joint_course()
    ids = torch.arange(env.num_envs)
    j = NS(ditch=d, cfg={"universal": {}}, xyz=torch.ones(env.num_envs, 3))
    for level in (0, 8):
        d.restore(level, 0)
        d.spawn(env, ids, torch.zeros(1024, 3), torch.zeros(1024, 4))
        d.drive(j, ids, d.heading)
        active = d.active & ~d.stairs
        expected = d.speeds[(d.width[active] / .05).round().long() - 1]
        assert (expected == 2.).all()
        assert (d.speed[d.stairs] == 1.5).all()
        torch.testing.assert_close(j.xyz[active, :2].norm(dim=1), expected)
        actor = policy_command(j)
        torch.testing.assert_close(actor[active, :2].norm(dim=1), torch.ones_like(expected))
        torch.testing.assert_close(actor[d.stairs, :2].norm(dim=1), torch.full_like(d.width[d.stairs], .96))
        torch.testing.assert_close(actor[~d.active, :2].norm(dim=1), torch.ones(256))
        d.crossed[0] = True
        d.drive(j, ids, d.heading)
        assert not policy_command(j)[0, :2].any()


def test_obstacle_signal_only_modulates_radius_during_cue_and_teacher_keeps_legacy_speed():
    from steadybot.training.mjlab_pipeline.jump import policy_command
    from steadybot.training.mjlab_pipeline.mopd import teacher_input
    env, d = joint_course()
    ids = torch.arange(env.num_envs)
    d.spawn(env, ids, torch.zeros(1024, 3), torch.zeros(1024, 4))
    j = NS(ditch=d, cfg={"universal": {}}, xyz=torch.ones(env.num_envs, 3))
    d.drive(j, ids, torch.full_like(d.width, .6))
    before = policy_command(j)
    physical = j.xyz.clone()
    d.triggered[1:] = True
    d.crossed[4] = True
    d.edge_distance[1:4] = torch.tensor([.9, .45, 0.])
    d.edge_distance[d.stairs] = .45
    cmd = policy_command(j)
    torch.testing.assert_close(cmd[[0, 4]], before[[0, 4]])
    torch.testing.assert_close(cmd[~d.active], before[~d.active])
    torch.testing.assert_close(cmd[:, 2], before[:, 2])
    torch.testing.assert_close(cmd[1:4, :2].norm(dim=1), torch.tensor([1., .96, .92]))
    torch.testing.assert_close(cmd[d.stairs, :2].norm(dim=1), torch.full_like(d.width[d.stairs], .96))
    torch.testing.assert_close(j.xyz, physical)
    inputs = torch.cat((torch.randn(len(cmd), 57), cmd), dim=1)
    rows = slice(None, d.count)
    restored = teacher_input(inputs[rows], d, rows)
    torch.testing.assert_close(restored[:, -3:], before[rows])
    torch.testing.assert_close(restored[:, :-3], inputs[rows, :-3])
    torch.testing.assert_close(inputs[:, -3:], cmd)
    d.cfg.pop("range_command")
    torch.testing.assert_close(policy_command(j), before)


def test_joint_takeoff_needs_confirmed_flight_and_rewards_correct_timing_once():
    env, d = joint_course()
    z = torch.zeros(1024)
    env.step_dt = .02
    env.sim.data = NS(subtree_com=torch.zeros(1024, 1, 3))
    env.scene = {"robot": NS(data=NS(root_link_lin_vel_w=torch.full((1024, 3), 1.5)))}
    j = NS(base=0, phase=z+2, departing=~z.bool(), vz=z+1.1, left=z.bool(), right=z.bool(),
           terms=dict(takeoff=z.clone(), apex=z.clone(), travel=z.clone()))
    d.speed.fill_(1.5)
    d.launched.fill_(True)
    d.triggered.fill_(True)
    d.confirmed = z.bool()
    d.launch_distance[:2] = torch.tensor([.03, .3])
    d.launch_distance[3:9] = torch.tensor([0., .06, .10, .14, .04, .04])
    d.triggered[8] = False
    def reward():
        d.flight_reward(j, env, torch.zeros(1024, 2), z.bool(), z.bool(), z)
    reward()
    assert not j.terms["takeoff"].any()
    j.departing.zero_()
    d.confirmed.fill_(True)
    d.launch_speed[2] = 2.5
    d.launch_speed[7] = 1.08
    reward()
    first = j.terms["takeoff"].clone()
    assert first[0] > first[1] > 0 and first[0] > first[2] and first[-1] == 0
    assert first[8] == 0
    assert ((first[[0,3,4,5,6,7]] - first[1]) * env.step_dt).tolist() == pytest.approx([5,5,5,2.5,0,5])
    assert d.pending_timing[[0,1,3,4,5,6,7,8,-1]].tolist() == pytest.approx([15,0,15,15,7.5,0,15,0,0])
    reward()
    torch.testing.assert_close(j.terms["takeoff"], first)


def test_joint_timing_credit_requires_stable_far_bank_and_clears_on_reset():
    env, d = joint_course()
    z = torch.zeros(1024)
    env.step_dt = .02
    d.spawn(env, torch.arange(1024), torch.zeros(1024, 3), torch.zeros(1024, 4))
    d.pending_timing.fill_(15.)
    d.spawn(env, torch.tensor([2]), torch.zeros(1, 3), torch.zeros(1, 4))
    class Scene(dict):
        env_origins = torch.zeros(1024, 3)
    env.scene = Scene(robot=NS(data=NS(heading_w=z, root_link_lin_vel_w=torch.zeros(1024, 3))))
    env.sim.data = NS(geom_xpos=torch.ones(1024, 2, 3), subtree_com=torch.zeros(1024, 1, 3))
    d.crossed.fill_(True)
    d.confirmed = z.bool()
    j = NS(base=0, phase=z, wheels=[0, 1], departing=z.bool(), touchdown=z.bool(), age=z,
           left=~z.bool(), right=~z.bool(), vz=z, xy_speed=z, yaw_rate=z, tilt_cosine=z+1,
           success=z.bool(), terms={k:z.clone() for k in ("travel","takeoff","landing","apex","failure")})
    no = z.bool()
    fall = no.clone()
    fall[1] = True
    gap = torch.zeros(1024, 2)
    d.step(j, env, fall, gap, no)
    assert not j.terms["landing"].any() and not d.pending_timing[1:3].any()
    env.sim.data.geom_xpos[3, 0, 0] = .01
    d.step(j, env, fall, gap, ~no)
    assert (j.terms["landing"][[0,1,2,3,-1]] * env.step_dt).tolist() == pytest.approx([15,0,0,0,0])
    assert not j.success.any()
    j.terms["landing"].zero_()
    d.step(j, env, fall, gap, ~no)
    assert not j.terms["landing"].any()


def test_joint_discounts_only_positive_ditch_runup():
    env, d = joint_course()
    env.step_dt = .02
    z = torch.zeros(1024)
    class Scene(dict):
        env_origins = torch.zeros(1024, 3)
    env.scene = Scene(robot=NS(data=NS(heading_w=z, root_link_lin_vel_w=torch.zeros(1024, 3))))
    env.sim.data = NS(geom_xpos=torch.zeros(1024, 2, 3), subtree_com=torch.zeros(1024, 1, 3))
    d.speed.fill_(1.5)
    d.confirmed = z.bool()
    j = NS(base=0, phase=z, wheels=[0, 1], departing=z.bool(), touchdown=z.bool(), age=z,
           left=~z.bool(), right=~z.bool(), vz=z, xy_speed=z, yaw_rate=z, tilt_cosine=z+1,
           success=z.bool(), terms=dict(travel=z+5, takeoff=z.clone(), apex=z.clone(), failure=z.clone(), landing=z.clone()))
    j.terms["travel"][1] = -5
    d.step(j, env, z.bool(), torch.zeros(1024, 2), z.bool())
    assert j.terms["travel"][[0, 1, -1]].tolist() == pytest.approx([1., -5., 5.])


def test_joint_overspeed_only_on_ground_before_push_and_relative_to_level():
    env, d = joint_course()
    z = torch.zeros(1024)
    env.step_dt = .02
    env.sim.data = NS(subtree_com=torch.zeros(1024, 1, 3))
    v = torch.full((1024, 3), 1.90)
    v[:2, 0] = torch.tensor([1.59, 1.725])
    env.scene = {"robot": NS(data=NS(root_link_lin_vel_w=v))}
    j = NS(base=0, phase=z.clone(), departing=z.bool(), vz=z, left=~z.bool(), right=~z.bool(),
           terms=dict(takeoff=z.clone(), apex=z.clone(), travel=z+4))
    d.speed.fill_(1.5)
    d.speed[3] = 2.
    j.phase[4] = 2
    d.crossed[5] = True
    j.left[6] = False
    j.terms["travel"][7] = -2.
    d.confirmed = z.bool()
    d.flight_reward(j, env, torch.zeros(1024, 2), z.bool(), z.bool(), z)
    assert j.terms["travel"][:8].tolist() == pytest.approx([4, -1, -12, 4, 4, 4, 4, -14], abs=1e-5)
    assert j.terms["travel"][-1] == 4


def test_joint_reach_protection_at_restart_and_recovery():
    from steadybot.training.mjlab_pipeline.mopd import Teachers
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
    t = Teachers.__new__(Teachers)
    t.config = load_scenario_program(Path("modes/universal_c/joint.json")).document["jump"]["universal"]["mopd"]
    t.replay = NS()
    t.protect_reach(79/128)
    assert t.reach_weight == 6 and t.replay.extra_reach == 7 and t.replay.reach_hold_steps == 100
    t.protect_reach(93/128)
    assert 1.5 < t.reach_weight < 6 and 0 < t.replay.extra_reach < 7
    t.protect_reach(98/128)
    assert t.reach_weight == 1.5 and t.replay.extra_reach == 0


def test_guard_uses_solo_not_rollout_and_releases_when_recovered(tmp_path):
    from steadybot.training.mjlab_pipeline.mopd import Teachers
    t = Teachers.__new__(Teachers)
    t.config = dict(reach_weight=1.5, reach_guard=dict(target=.72, floor=.55, max_multiplier=3, extra_replays=5))
    t.replay = NS()
    t.protect_reach(.33)
    assert t.reach_weight == 4.5 and t.replay.extra_reach == 5
    t.protect_reach(.65)
    assert 1.5 < t.reach_weight < 4.5 and 0 < t.replay.extra_reach < 5
    report = tmp_path / "evaluations/11400/universal_11400.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(dict(evaluation=dict(seed=742, updates=11400, trials_per_task=128,
                                                    front_only=False), success=dict(reach=93/128))))
    t.restore_reach(tmp_path / "model_11399.pt", 11400, .33)
    assert t.reach_weight == 1.5 and t.replay.extra_reach == 0
    t.restore_reach(tmp_path / "model_11425.pt", 11426, .33)
    assert t.reach_weight == 4.5


def test_joint_ranking_counts_course_stops_and_protects_reach(tmp_path):
    from steadybot.training.mjlab_pipeline.mopd import save_best
    output = tmp_path / "eval"
    output.mkdir()
    for name in ("ditch", "stop"):
        (output / f"{name}.json").write_text(json.dumps(dict(successes=0, trials=128)))
    (output / "probe.json").write_text(json.dumps({
        side: dict(stood=0, trials=128) for side in ("supine", "prone")
    }))
    for i, (reach, wins) in enumerate(((98, 3), (93, 49), (43, 50))):
        path = tmp_path / f"model_{i}.pt"
        path.write_text(str(i))
        (output / "course.json").write_text(json.dumps(dict(successes=wins, crossed=128, trials=128, width=.05)))
        (output / f"universal_{i}.json").write_text(json.dumps(dict(success=dict(reach=reach/128))))
        save_best(path, output, i)
    best = json.loads((tmp_path / "best_mopd.json").read_text())
    assert best["course"] == 49/128 and best["reach"] == 93/128
    assert (tmp_path / "best_mopd.pt").read_text() == "1"
