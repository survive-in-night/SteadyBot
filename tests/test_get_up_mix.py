from types import SimpleNamespace
import torch
from steadybot.training.mjlab_pipeline.get_up import score


def test_get_up_requires_continuous_stance_and_leaves_other_rewards_alone():
    z = torch.zeros(3)
    j = SimpleNamespace(actual=z+.2, rising=torch.tensor([True, True, False]),
                        xy_speed=z, yaw_rate=z, vz=z, rise_hold=z.clone(), rise_best=z.clone(),
                        get_up={"hold_s":1.}, fall=z.bool(),
                        terms={k:z+3 for k in ("level","reach","effort","failure")})
    gravity = torch.tensor([[0.,0.,-1.]]).expand(3,3)
    for i in range(50):
        success = score(j, torch.tensor([False,i==25,False]), gravity, ~z.bool(), .02)
        assert success.tolist() == [i==49, False, False]
    assert all(value[2]==3 for value in j.terms.values())
