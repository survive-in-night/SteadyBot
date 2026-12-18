import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from steadybot.training.mjlab_pipeline.jump_imitation import Imitation, losses
from steadybot.training.mjlab_pipeline.wheel_residual import REACH, WheelGuide, ramp


def fixture():
    cfg = json.loads(Path("modes/universal_c/reach_terrain.json").read_text())["jump"]
    xyz = torch.tensor([[0., 1., .2], [1., 0., .2], [0., 0., .2], [0., -1., .2]])
    j = NS(cfg=cfg, manual=False, xyz=xyz, task=torch.full((4,), REACH),
           skills=NS(updates=2222), guide=NS(demo=torch.zeros(4, 8)))
    return j


def test_schedule():
    cfg = fixture().cfg["universal"]["wheel_assist"]
    values = [ramp(cfg, i) for i in [0, 499, 500, 750, 1250, 1875, 2500, 3499]]
    assert values[:2] == [0, 0]
    assert 0 < values[2] < .01
    assert values[3:] == pytest.approx([.6, .6, .3, 0, 0])
    assert "wheel_assist" not in Path("modes/universal_c/jump_mix.json").read_text()


def test_reference_and_bypass():
    j = fixture()
    w = WheelGuide(j)
    w.schedule(750)
    raw = torch.full((4, 8), .5)
    action = raw.clone()
    w.apply(j, action, False)
    assert w.teacher[0, 0] < 0 < w.teacher[0, 1]
    assert w.teacher[1, 0] == w.teacher[1, 1] > 0
    assert w.teacher[3, 0] > 0 > w.teacher[3, 1]
    assert torch.all(w.teacher[2] == 0)
    assert torch.allclose(action[2, 2::4], torch.full((2,), .26))
    assert torch.equal(action[3], raw[3])
    assert torch.equal(action[:, [0,1,3,4,5,7]], raw[:, [0,1,3,4,5,7]])
    assert w.snapshot(torch.arange(4)).shape == (4, 11)
    for step, manual, off, task in [(499,False,False,REACH), (2500,False,False,REACH),
                                    (750,True,False,REACH), (750,False,True,REACH),
                                    (750,False,False,0)]:
        w.schedule(step)
        j.manual = manual
        j.task.fill_(task)
        action = raw.clone()
        w.apply(j, action, off)
        assert torch.equal(action, raw) and not w.strength.any()


def test_resume_masks_gradients_and_fade():
    j = fixture()
    env = NS(jump=j, ppo_updates=750)
    algo = NS(storage=NS(actions=torch.zeros(1,4,8), num_envs=4),
              world_replay=True, num_mini_batches=1)
    imitation = Imitation(algo, env, j.cfg["imitation"])
    imitation.start(None, None)
    imitation.targets.zero_()
    w = imitation.guide.wheels
    w.apply(j, torch.zeros(4, 8), False)
    j.xyz.zero_()
    imitation.after_step(0, None, torch.tensor([True,False,True,True]))
    mean = torch.full((1,4,8), .1, requires_grad=True)
    def objective():
        return (losses(mean, imitation.targets, None, None, wheels=True) * imitation.weights).sum()
    first = objective()
    first.backward()
    assert first > 0 and mean.grad[0,0,2] > 0 and mean.grad[0,0,6] < 0
    assert not mean.grad[0,[1,3]].any()
    assert not mean.grad[..., [0,1,3,4,5,7]].any()
    env.ppo_updates = 1875
    assert imitation.finish() == .6
    assert w.peak == .3
    imitation.targets[...,7] *= .5
    assert torch.allclose(objective(), first * .5)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replay_changes_schedule_without_recapture():
    j = fixture()
    j.xyz = j.xyz.cuda().repeat(4096, 1)
    j.task = j.task.cuda().repeat(4096)
    w = WheelGuide(j)
    w.schedule(499)
    mean = torch.zeros(16384, 8, device="cuda", requires_grad=True)
    target = torch.zeros(16384, 16, device="cuda")

    def run():
        action = mean.detach().tanh()
        w.apply(j, action, False)
        target[:, 7].copy_(w.strength)
        target[:, 9:11].copy_(w.teacher)
        loss = losses(mean, target, None, None, wheels=True)[2]
        return action, torch.autograd.grad(loss, mean)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        action, gradient = run()
    for step in (499, 500, 750, 2500):
        w.schedule(step)
        graph.replay()
        assert bool(gradient.any()) == bool(action.any()) == (500 <= step < 2500)
        assert not gradient[3::4].any() and not action[3::4].any()
        assert torch.isfinite(gradient).all()
