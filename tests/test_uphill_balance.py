from pathlib import Path
from types import SimpleNamespace

import torch

from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

from steadybot.training.mjlab_pipeline.uphill import (
    adjusted_tilt, allowance, support_geometry, support_reward,
)
from steadybot.training.mjlab_pipeline.jump import forward_pitch_guard, tilt_credit
from steadybot.training.mjlab_pipeline.wheel_residual import REACH, WheelGuide


def profile():
    return load_scenario_program(Path("modes/universal_c/reach_terrain.json")).document["jump"]


def test_support_on_grade_and_banked_ground():
    gradient = torch.tensor([[.2, 0.], [-.2, 0.], [0., .2], [0., 0.]])
    centers = torch.zeros(4, 2, 3)
    centers[:, :, 1] = torch.tensor([.162, -.162])
    axis = torch.tensor([0., 1., 0.]).expand_as(centers)
    forward = torch.tensor([1., 0.]).expand(4, 2)
    grade, offset = support_geometry(centers, axis, gradient[:, None].expand(-1, 2, -1),
                                     torch.zeros(4, 3), forward)
    torch.testing.assert_close(grade, gradient[:, 0].atan().rad2deg())
    torch.testing.assert_close(offset, -.075 * gradient[:, 0] / (1.04 ** .5))
    assert offset[0] < 0 and offset[1] > 0


def test_pitch_relief_retains_roll_and_hard_cutoff():
    u = profile()["universal"]
    on = torch.ones(8, dtype=torch.bool)
    grade = torch.tensor([0, 5, 10, 15, 20, -5, 15, 15.])
    extra = allowance(grade, on)
    torch.testing.assert_close(extra, torch.tensor([0., 1., 4., 7., 7., 0., 7., 7.]))
    assert not allowance(grade, ~on).any()
    pitch = torch.tensor([6., 6., 6., 6., 13., 6., 0., -6.]).deg2rad()
    roll = torch.tensor([0., 0., 0., 0., 0., 0., 7., 0.]).deg2rad()
    gravity = torch.stack((pitch.sin(), roll.sin()*pitch.cos(), -roll.cos()*pitch.cos()), 1)
    adjusted, _ = adjusted_tilt(gravity, extra, 3., 12.)
    cost, _ = forward_pitch_guard(gravity, torch.zeros_like(gravity), on, u["forward_pitch"], extra)
    credit, blocked = tilt_credit(adjusted, on, u["tilt_credit"])
    assert cost[0] > cost[1] > cost[2] == cost[3] == 0
    assert credit[3] == 1 and blocked[4] and credit[4] == 0
    torch.testing.assert_close(adjusted[5:], -gravity[5:, 2])


def test_support_requires_progress_and_ground_drive():
    cfg = profile()["universal"]["uphill_balance"]
    delta = torch.tensor([0., .035, 0., 0., 0., 0., 0.])
    speed = torch.tensor([.2, .2, -.3, 0., .2, .2, .2])
    grade = torch.tensor([15.,15.,15.,15.,0.,15.,15.])
    reward = support_reward(delta, grade, speed, torch.arange(7) != 5, torch.arange(7) != 6, cfg)
    assert reward[0] > 0 and reward[1] < 0 and not reward[2:].any()


def test_climb_response_releases_drive_without_changing_solo_or_turn():
    xyz = torch.tensor([[1.,0.,.2],[0.,1.,.2],[0.,0.,.2],[1.,0.,.2]])
    j = SimpleNamespace(xyz=xyz, cfg=profile(), manual=False, task=torch.full((4,), REACH))
    # ClimbAssist operates on wheel speed commands only.
    from steadybot.training.mjlab_pipeline.hardware import ROBOT
    j.cfg["universal"]["wheel"] = ROBOT["wheel_velocity"].copy()
    w = WheelGuide(j)
    w.schedule(1076)
    packet = torch.zeros(4, 57)
    packet[:, 2] = 9.81
    packet[:, 43:48:3] = -2.
    for i in range(50):
        w.prepare(packet, .02)
        baseline = w.legs.teacher.clone()
        w.apply(j, torch.zeros(4, 8), False)
        if i == 0:
            initial = w.final.clone()
    assert w.climb.activity[0] > .9 and not w.climb.activity[1:].any()
    assert w.final[0].mean() < initial[0].mean()
    assert (w.legs.teacher[0,:4] < baseline[0,:4]).all()
    torch.testing.assert_close(w.legs.teacher[1:], baseline[1:])
    assert not w.final[3].any()
    w.legs.tilt[0, 1] = .07
    w.apply(j, torch.zeros(4, 8), False)
    assert w.climb.prepare_weight[0] == 0
    assert w.final[0].mean() >= initial[0].mean()
    w.climb.reset(torch.tensor([0]))
    assert not w.climb.state[0].any()
    w.schedule(2500)
    w.prepare(packet, .02)
    w.apply(j, torch.zeros(4, 8), False)
    assert not w.climb.activity.any() and not w.final.any()
