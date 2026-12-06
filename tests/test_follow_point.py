import torch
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
