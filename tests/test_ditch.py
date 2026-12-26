from types import SimpleNamespace as NS
from pathlib import Path
import os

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
