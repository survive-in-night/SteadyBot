from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from steadybot.training.mjlab_pipeline.jump_imitation import Imitation, losses
from steadybot.training.mjlab_pipeline.wheel_residual import REACH, WheelGuide, ramp


def fixture():
    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    # Historical velocity-mode gains for the legacy controller tests.
    cfg["universal"]["wheel_assist"].update(peak=.6, loss=.5)
    cfg["universal"]["wheel"] = {"limit_rad_s": 28., "kd": 15., "ki": 5.}
    xyz = torch.tensor([[0., 1., .2], [1., 0., .2], [0., 0., .2], [0., -1., .2]])
    j = NS(cfg=cfg, manual=False, xyz=xyz, task=torch.full((4,), REACH),
           skills=NS(updates=2222), guide=NS(demo=torch.zeros(4, 8)))
    del j.cfg["universal"]["leg_assist"]
    return j


def test_torque_policy_retains_both_wheel_actions():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    w = WheelGuide(j)
    w.schedule(750)
    action = torch.rand(4, 8)
    expected = action[:, 2::4].clone()
    w.apply(j, action, False)
    torch.testing.assert_close(action[:, 2::4], expected)
    assert not w.strength.any() and w.climb is None and not w.boost


def test_schedule():
    cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]["universal"]["wheel_assist"]
    values = [ramp(cfg, i) for i in [0, 499, 500, 750, 1250, 1875, 2500, 3499]]
    assert values[:2] == [0, 0]
    assert 0 < values[2] < .01
    assert values[3:] == pytest.approx([.95, .95, .475, 0, 0])
    mix = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    cfg = mix["universal"]["wheel_assist"]
    assert [ramp(cfg, i) for i in (3499,3650,4250,5500)] == [0,.95,.95,0]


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


def test_leg_reference_loss_and_reset():
    from steadybot.training.mjlab_pipeline.jump_residual import Guide
    from steadybot.training.mjlab_pipeline.universal import pack

    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    j.cfg["universal"]["wheel"] = {"limit_rad_s": 28., "kd": 15., "ki": 5.}
    j.age = torch.zeros(4)
    j.ticks = j.age.long()
    j.guide = Guide(j)
    imu = torch.zeros(4, 5, 6)
    imu[:, 0, 2] = 9.81
    imu[0, 0, 3:5] = 1.
    cmd = torch.zeros(4, 8)
    cmd[1, 2::4] = .5
    packet = pack(imu, torch.zeros_like(cmd), torch.zeros_like(cmd), cmd, torch.zeros(4,3))
    term = NS(dead_zone=torch.zeros(4,1))
    env = NS(jump=j, ppo_updates=750, step_dt=.02, hardware=packet,
             action_manager=NS(get_term=lambda name: term))
    algo = NS(storage=NS(actions=torch.zeros(1,4,8), num_envs=4),
              world_replay=True, num_mini_batches=1)
    im = Imitation(algo, env, j.cfg["imitation"])
    im.start(None, None)
    w = im.guide.wheels
    g = w.legs
    for step in (750, 2200, 2400, 2500):
        w.schedule(step)
        im.before_step(0, None)
        action = torch.full((4,8), .15)
        w.apply(j, action, False)
        assert torch.all(action[3] == .15)
        assert g.teacher[0, 2] < g.teacher[0, 3]
        assert g.teacher[0, 4] < 0 and g.teacher[0, 5] < 0
        assert g.teacher[0, :2].mean() < g.teacher[2, :2].mean() < g.teacher[1, :2].mean()
        assert g.snapshot(torch.arange(4)).shape == (4, 24)
        j.guide.reset(torch.tensor([0]))
        assert not g.tilt[0].any()
        im.after_step(0, None, torch.tensor([True, True, False, True]))
        mean = torch.full((1,4,8), .2, requires_grad=True)
        aux = losses(mean, im.targets, None, None, wheels=True, legs_cfg=im.legs_cfg)
        (aux * im.weights).sum().backward()
        assert not mean.grad[0, 2:].any()
        for i, end in enumerate((2200, 2400, 2500)):
            assert bool(aux[i]) == (step < end)
            assert bool(mean.grad[0, 0, [0,1,3][i]]) == (step < end)
        env.ppo_updates = step + 1
        im.finish()
    w.schedule(750)
    w.apply(j, action, True)
    assert not g.strength.any()


def test_feedback_boost_for_stalled_drive_and_turn():
    j = fixture()
    w = WheelGuide(j)
    w.schedule(650)
    packet = torch.zeros(4, 57)
    w.prepare(packet, .02)
    w.apply(j, torch.zeros(4, 8), False)
    assert w.extra[0, 0] < 0 < w.extra[0, 1]
    assert w.extra[0].sum() == 0
    assert torch.allclose(w.final[1] * w.limit, torch.full((2,), 6.4))
    assert not w.extra[2:].any()
    # Full yaw feedback and full rolling speed remove the extra correction.
    packet[0, 5] = 1.4
    packet[1, 43:48:3] = 12.
    w.prepare(packet, .02)
    w.apply(j, torch.zeros(4, 8), False)
    assert not w.extra.any()
    packet.zero_()
    packet[:, 4] = 1.6
    w.prepare(packet, .02)
    w.apply(j, torch.zeros(4, 8), False)
    assert not w.extra.any()
    w.prepare(packet.zero_(), .02)
    w.apply(j, torch.full((4, 8), -1.), False)
    assert w.extra[1, 0] * w.limit == pytest.approx(8.)
    assert w.final.abs().max() <= 1
    w.apply(j, torch.zeros(4, 8), True)
    assert not w.extra.any()
    w.schedule(1250)
    w.apply(j, torch.zeros(4, 8), False)
    peak = w.extra.clone()
    w.schedule(1875)
    w.apply(j, torch.zeros(4, 8), False)
    # The base blend also fades, so compare with a fixed unassisted input.
    w.final.zero_()
    w.correct(~w.solo, w.phase == 2, torch.ones(4)*.8, torch.zeros(4), torch.zeros(4))
    assert w.extra[1, 0] * w.limit == pytest.approx(3.2)
    assert peak[1, 0] > 0
    w.schedule(2500)
    w.apply(j, torch.zeros(4, 8), False)
    assert not w.extra.any()


def test_feedback_yields_to_balance_and_braking():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    j.cfg["universal"]["wheel"] = {"limit_rad_s": 28., "kd": 15., "ki": 5.}
    j.cfg["universal"]["wheel_assist"]["peak"] = .6
    w = WheelGuide(j)
    w.schedule(750)
    w.legs.tilt[0, 0] = .21
    w.legs.tilt[1, 1] = -.21
    j.xyz[2, :2] = .2
    w.apply(j, torch.zeros(4, 8), False)
    assert not w.extra.any()
    w.legs.tilt.zero_()
    j.xyz[0, 1] = -1
    w.apply(j, torch.zeros(4, 8), False)
    assert w.extra[0, 0] > 0 > w.extra[0, 1]
    assert not w.extra[2:].any()


def test_direct_gravity_residual_is_common_bounded_and_training_only():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]
    j.uphill_active = torch.ones(4, dtype=torch.bool)
    j.support = torch.ones(4, 2, dtype=torch.bool)
    j.uphill_grade = torch.tensor([0., 23., 23., 23.])
    j.body_mass = 3.04
    j.pitch_rate = j.yaw_rate = j.pitch_sine = torch.zeros(4)
    j.mix = NS(distance=torch.tensor([2., 2., .55, 2.]), terrain=NS(along=torch.zeros(4),
        slip_time=torch.zeros(4, 2), climb_delay=torch.zeros(4), rollback_time=torch.zeros(4)))
    j.com_offset = torch.zeros(4)
    w = WheelGuide(j)
    raw = torch.zeros(4, 8)
    raw[:, 2] = .02
    for step, off in [(850, False), (1875, False), (2500, False), (850, True)]:
        w.schedule(step)
        action = raw.clone()
        w.apply(j, action, off)
        delta = action - raw
        assert not delta[[0, 2, 3]].any()
        assert delta[1, 2].item() == pytest.approx(delta[1, 6].item())
        from steadybot.training.mjlab_pipeline.wheel_residual import RADIUS
        load = .5 * j.body_mass * 9.81 * RADIUS * j.uphill_grade[1].deg2rad().sin().item()
        needed = 1.15 * load / 4.8 + .075 - .01
        assert delta[1, 2].item() == pytest.approx(0 if off else needed * ramp(w.cfg, step))
    w.schedule(850)
    j.mix.terrain.rollback_time[1] = .8
    def assist():
        action = raw.clone()
        w.apply(j, action, False)
        assert action.abs().max() <= 1
        return (action - raw)[1, 2].item()
    j.com_offset[1] = -.01
    preparing = assist()
    j.com_offset[1] = .010
    climbing = assist()
    j.mix.terrain.slip_time[1, 0] = .15
    assert 0 < assist() < preparing < climbing
    j.support[1, 0] = False
    action = raw.clone()
    w.apply(j, action, False)
    torch.testing.assert_close(action[:, 2::4], raw[:, 2::4])


def test_mix_keeps_jump_and_climb_labels_separate():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    j.task = torch.tensor([8, 3, 5, 7])
    j.xyz[:, :2] = torch.tensor([1., 0.])
    j.phase = torch.tensor([0, 0, 2, 0])
    j.uphill_active = torch.ones(4, dtype=torch.bool)
    j.support = torch.ones(4, 2, dtype=torch.bool)
    j.uphill_grade = torch.full((4,), 16.)
    j.body_mass = 3.04
    j.pitch_rate = j.yaw_rate = j.pitch_sine = j.com_offset = torch.zeros(4)
    j.mix = NS(distance=torch.full((4,), 2.), brake=torch.zeros(4, dtype=torch.bool),
               terrain=NS(along=torch.zeros(4), slip_time=torch.zeros(4, 2),
                          climb_delay=torch.zeros(4), rollback_time=torch.zeros(4)))
    algo = NS(storage=NS(actions=torch.zeros(1,4,8), num_envs=4), world_replay=True, num_mini_batches=1)
    j.skills.updates = 200
    im = Imitation(algo, NS(jump=j, ppo_updates=3700, scene={"robot": NS(data=None)}), j.cfg["imitation"])
    im.start(None, None)
    im.targets.zero_()
    action = torch.zeros(4, 8)
    im.guide.wheels.apply(j, action, False)
    assert (action[:2, 2] > 0).all() and not action[2:].any()
    j.guide.demo[2, :4] = .4
    j.guide.demo[2, 5] = 1.
    im.after_step(0, None, torch.ones(4, dtype=torch.bool))
    mean = torch.zeros_like(action, requires_grad=True)
    aux = losses(mean, im.targets[0], torch.ones(2, 4), .14, True, im.legs_cfg)
    assert aux[3] > 0 and aux[-1] > 0
    (aux * im.weights).sum().backward()
    assert mean.grad[2, 0] < 0 and mean.grad[0, 2] < 0 and not mean.grad[3].any()
    im.guide.wheels.schedule(5500)
    action.zero_()
    im.guide.wheels.apply(j, action, False)
    assert not action.any()


def test_jump_wheel_phases_solo_and_common_torque_loss():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    j.task = torch.tensor([4, 5, 4, 3])
    j.xyz[:, 2] = .8
    w = WheelGuide(j)
    w.schedule(6000)
    robot = NS(projected_gravity_b=torch.full((4, 3), .1), root_link_ang_vel_b=torch.zeros(4, 3))
    solo = torch.tensor([False, False, True, False])
    raw = torch.zeros(4, 8)
    raw[:, 2], raw[:, 6] = .1, -.1
    for phase, gain in enumerate(w.jump_gains):
        j.phase = torch.full((4,), phase)
        action = raw.clone()
        w.stabilize_jump(j, action, solo, .8, robot)
        torch.testing.assert_close(action[:2, 2::4], raw[:2, 2::4] + .8 * gain * .2)
        assert torch.equal(action[2:], raw[2:])
    targets = torch.zeros(4, 22)
    targets[:, 9:11] = w.teacher
    targets[:, 21] = w.jump_strength
    mean = torch.zeros_like(raw, requires_grad=True)
    loss = losses(mean, targets, torch.ones(2, 4), .14, True, {})[-1]
    loss.backward()
    assert mean.grad[0, 2] == mean.grad[0, 6] < 0 and not mean.grad[2:].any()
    action = raw.clone()
    w.stabilize_jump(j, action, solo, 0., robot)
    assert torch.equal(action, raw) and not w.jump_strength.any()


def test_uphill_jump_assist_solo_slip_and_fade():
    j = fixture()
    j.cfg = load_scenario_program(Path("modes/universal_c/jump_mix.json")).document["jump"]
    j.task = torch.tensor([5, 5, 5, 4])
    j.xyz[:] = torch.tensor([.5, 0., .8])
    j.support = torch.ones(4, 2, dtype=torch.bool)
    j.phase = torch.ones(4)
    j.mix = NS(uphill_grade=torch.ones(4), terrain=NS(
        along=torch.zeros(4), slip_time=torch.tensor([[0., 0.], [0., 0.], [.2, 0.], [0., 0.]])))
    wheels = WheelGuide(j)
    robot = NS(projected_gravity_b=torch.zeros(4, 3), root_link_ang_vel_b=torch.zeros(4, 3))
    solo = torch.tensor([False, True, False, False])
    for step, expected in [(10250, .072), (10700, .036), (10900, 0.)]:
        wheels.schedule(step)
        action = torch.zeros(4, 8)
        wheels.stabilize_jump(j, action, solo, 0., robot, allow_launch=True)
        torch.testing.assert_close(action[0, 2::4], torch.full((2,), expected))
        assert not action[1:].any()
    wheels.schedule(10250)
    for phase in (0, 3, 4, 5):
        j.phase.fill_(phase)
        wheels.stabilize_jump(j, action, solo, 0., robot, allow_launch=True)
        assert not action.any()
