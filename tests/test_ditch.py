from types import SimpleNamespace as NS
from pathlib import Path
import json
import os

import pytest
import torch

from steadybot.entrypoints import ditch_queue
from steadybot.training.mjlab_pipeline.ditch import Ditch
from steadybot.training.mjlab_pipeline.mopd import objective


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


def test_mopd_truncates_and_detaches():
    logp = torch.tensor([0.,0.,0.,0.],requires_grad=True)
    teacher = torch.tensor([1.,-1.,2.,3.],requires_grad=True)
    objective(logp, torch.tensor([0.,0.,-1.,1.]), teacher).backward()
    torch.testing.assert_close(logp.grad, torch.tensor([-.25,.25,0.,0.]))
    assert teacher.grad is None


def test_handoff(monkeypatch, tmp_path):
    calls = []
    def train(folder, profile, config, count, source):
        calls.append((profile,count,source.name))
        return folder / profile
    q = ditch_queue.queue
    monkeypatch.setattr(q, "train", train)
    monkeypatch.setattr(q, "release_viewer", lambda path: None)
    monkeypatch.setattr(q, "check_checkpoint", lambda path, step: None)
    for name in ("MIX","DITCH"):
        monkeypatch.setenv("STEADYBOT_TEACHER_" + name, "")
    ditch_queue.continue_training(Path("model_10999.pt"), tmp_path)
    assert calls == [("ditch",2000,"model_10999.pt"),("mopd",1000,"model_12999.pt")]
    assert Path(os.environ["STEADYBOT_TEACHER_MIX"]).name == "model_10999.pt"
    assert Path(os.environ["STEADYBOT_TEACHER_DITCH"]).name == "model_12999.pt"
    calls.clear()
    ditch_queue.continue_training(Path("model_10999.pt"), tmp_path, Path("model_11150.pt"))
    assert calls == [("ditch",1849,"model_11150.pt"),("mopd",1000,"model_12999.pt")]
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
