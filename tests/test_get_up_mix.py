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


def test_get_up_only_expands_delayed_hip_targets():
    from steadybot.training.mjlab_pipeline.get_up import encode_hips

    normal = torch.tensor([[-20., 30.]]).deg2rad()
    commands = torch.ones(3, 8)
    commands[:, 0] = -1.
    commands[1, 0], commands[1, 4] = .5, -.5
    original = commands.clone()
    encode_hips(commands, torch.tensor([True, True, False]), normal, 90)
    hips = commands[:, 0::4]
    angles = hips * torch.where(hips < 0, -normal[0, 0], normal[0, 1])
    torch.testing.assert_close(angles.rad2deg(), torch.tensor([[-90., 90.], [45., -45.], [-20., 30.]]))
    assert torch.equal(commands.view(3, 2, 4)[:, :, 1:], original.view(3, 2, 4)[:, :, 1:])


def test_reserved_jump_worlds_keep_commands_across_resets_and_slots():
    from steadybot.training.mjlab_pipeline.jump_mix import jump_groups, sample_task

    weights = [5, 10, 5, 5, 35, 15, 5, 10, 10]
    ids = torch.arange(16384)
    groups = jump_groups(ids, len(ids), weights, .2)
    assert (groups == 4).sum() == 4588
    assert (groups == 5).sum() == 1966
    for ordinary in (False, True):
        for subset in (ids, ids[::7]):
            g = groups[subset]
            task, xyz = sample_task(torch.rand(len(g), 4), weights, 3, ordinary,
                                    groups=g, get_up_fraction=.2)
            assert torch.equal(task[g >= 0], g[g >= 0])
            assert (xyz[g >= 0, 2] > .5).all()
            assert (xyz[g == 4, :2] == 0).all()
            assert (xyz[g == 5, :2].norm(dim=1) > 0).all()
            if ordinary:
                assert (xyz[g < 0, 2] <= .5).all()


def test_get_up_reservation_survives_partial_resets_and_command_changes():
    from steadybot.training.mjlab_pipeline.jump_mix import GET_UP_GROUP, jump_groups, sample_task

    weights = [5, 10, 5, 5, 35, 15, 5, 10, 10]
    ids = torch.arange(16384)
    groups = jump_groups(ids, len(ids), weights, .2, reserve_get_up=True)
    assert [(groups == k).sum().item() for k in (4, 5, GET_UP_GROUP, -1)] == [4588, 1966, 1638, 8192]
    for subset in (ids, ids[::5]):
        g = groups[subset]
        for ordinary in (False, True):
            task, xyz = sample_task(torch.rand(len(g), 4), weights, 3, ordinary, groups=g)
            assert (task[g == GET_UP_GROUP] == 0).all()
            assert (xyz[g == GET_UP_GROUP] == torch.tensor([0., 0., .2])).all()
            assert torch.equal((task == 4) | (task == 5), g >= 0)
