from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from steadybot.training.mjlab_pipeline.ditch import Ditch
from steadybot.training.mjlab_pipeline.ditch_rewards import GapRewards
from steadybot.training.mjlab_pipeline.jump import jump_height_bonus, landing_score
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program


@pytest.fixture
def trial():
    z = torch.zeros(8)
    cfg = dict(
        gap_rewards=dict(preload_speed_ratio=.9, preload_cost_per_s=12., range_bonus=6.,
                         clean_landing_bonus=8.),
        overspeed=dict(margin_m_s=.1, ramp_m_s=.25),
    )
    d = NS(cfg=cfg, active=~z.bool(), stairs=z.bool(), width=z+.10, speed=z+1.5,
           triggered=~z.bool(), crossed=z.bool(), launched=z.bool(), confirmed=z.bool(),
           launch_speed=z+1.5)
    d.stairs[6] = True
    d.active[7] = False
    j = NS(base=0, phase=z.clone(), left=z.bool(), right=z.bool(),
           departing=z.bool(), touchdown=z.bool(), terms=dict(travel=z.clone(), landing=z.clone()))
    env = NS(step_dt=.02, sim=NS(data=NS(subtree_com=torch.zeros(8, 1, 3))),
             scene={"robot": NS(data=NS(root_link_lin_vel_w=torch.zeros(8, 3)))})
    r = GapRewards(d)
    failed, landed = z.bool(), z.bool()

    def frame(rear, x, clearance=.03):
        env.sim.data.subtree_com[:, 0, 0] = x
        for value in j.terms.values():
            value.zero_()
        r.step(d, j, env, z+rear, torch.full((8, 2), clearance), failed, landed)
        return (j.terms["travel"] * env.step_dt, j.terms["landing"] * env.step_dt)

    return NS(d=d, j=j, r=r, frame=frame, vx=env.scene["robot"].data.root_link_lin_vel_w[:, 0],
              failed=failed, landed=landed)


def test_height_stays_scored_against_original_request_after_commanded_stop(trial):
    d, r = trial.d, trial.r
    d.gap_rewards = r
    height = torch.full((8,), .10)
    landing_score(height, height, trial.landed, ~trial.landed, d)
    d.crossed.fill_(True)
    stopped = torch.zeros_like(height)
    assert not landing_score(height, stopped, trial.landed, trial.landed, d)[0].any()
    trial.landed.fill_(True)
    goal, error, good = landing_score(height, stopped, trial.landed, ~trial.landed, d)
    assert not stopped.any()
    torch.testing.assert_close(goal, torch.tensor([.1] * 6 + [0., 0.]))
    assert error[0] == 0 and good[:6].all() and not good[6:].any()
    assert not landing_score(stopped, stopped, trial.landed, ~trial.landed, d)[2].any()
    assert not landing_score(height, stopped, trial.landed, ~trial.landed)[2].any()
    bonus = jump_height_bonus(height, goal, ~trial.landed, trial.landed, .1,
                              dict(jump_height=8., shortfall=3.))
    assert bonus[0] == 4 and not bonus[6:].any()
    r.reset(torch.tensor([0]))
    assert r.goal[0] == 0 and r.goal[1] > 0
    assert not landing_score(stopped, stopped, trial.landed, ~trial.landed, d)[2][0]


def test_speed_loss_only_during_supported_crouch_before_crossing(trial):
    d, j = trial.d, trial.j
    j.left.fill_(True)
    j.right.fill_(True)
    j.phase.fill_(1)
    trial.vx[:2] = torch.tensor([.675, 1.35])
    d.speed[1] = 2.
    j.phase[2] = 2
    d.crossed[3] = True
    j.right[4] = False
    trial.failed[5] = True
    travel, _ = trial.frame(-.1, 0.)
    torch.testing.assert_close(travel, torch.tensor([-.12, -.06] + [0.]*6))
    trial.vx.fill_(2.)
    assert not trial.frame(-.1, 0.)[0].any()


def test_range_requires_real_flight_and_advancing_wheels_and_mass(trial):
    d, j, frame = trial.d, trial.j, trial.frame
    d.launched.fill_(True)
    j.departing.fill_(True)
    frame(-.02, 0.)
    j.departing.zero_()
    assert not frame(.02, .04)[0].any()
    d.confirmed.fill_(True)
    d.launch_speed[1:4] = torch.tensor([1.725, 2., -.5])
    d.launched[4] = False
    trial.failed[5] = True
    travel, _ = frame(.08, .07)
    torch.testing.assert_close(travel, torch.tensor([3., 1.5] + [0.]*6))
    d.confirmed.zero_()
    assert not frame(.01, .13)[0].any()
    assert not frame(.05, .13)[0].any()
    assert frame(.15, .16)[0][0] == pytest.approx(3.)
    assert not frame(.2, .2)[0].any()


def test_direct_bonus_paid_once_after_stable_landing_and_never_after_lip_recovery(trial):
    d, j, frame = trial.d, trial.j, trial.frame
    d.launched.fill_(True)
    j.departing.fill_(True)
    frame(-.02, 0.)
    j.departing.zero_()
    d.confirmed.fill_(True)
    d.launch_speed[4] = 2.
    frame(.05, .08)
    d.confirmed.zero_()
    j.touchdown.fill_(True)
    d.crossed.fill_(True)
    d.crossed[1] = False
    trial.failed[2] = True
    travel, landing = frame(.11, .13, 0.)
    assert not landing.any()
    assert travel[:3].tolist() == pytest.approx([3., 0., 0.])
    j.touchdown.zero_()
    d.crossed[1] = True
    trial.r.reset(torch.tensor([3]))
    trial.failed[5] = True
    trial.landed.fill_(True)
    travel, landing = frame(.15, .2, 0.)
    assert not travel.any()
    torch.testing.assert_close(landing, torch.tensor([8.] + [0.]*7))
    assert not frame(.16, .21, 0.)[1].any()


@pytest.mark.parametrize("name", ["joint", "ditch", "mopd", "stairs"])
def test_gap_rewards_are_opt_in_and_clear_on_partial_spawn(name):
    program = load_scenario_program(Path(f"modes/universal_c/{name}.json"))
    cfg = program.document["jump"]["universal"]["ditch"]
    env = NS(num_envs=128, device="cpu", cfg=NS(seed=742), steadybot_episode_counters=torch.zeros(128),
             sim=NS(mj_model=NS(geom=lambda name: NS(id=0)), model=NS(geom_pos=torch.zeros(128, 1, 3))),
             scene=NS(env_origins=torch.zeros(128, 3)), push_schedule=torch.zeros(128, 3))
    d = Ditch(env, cfg)
    assert (d.gap_rewards is not None) == (name == "joint")
    if d.gap_rewards is not None:
        d.gap_rewards.best.fill_(1.)
        d.gap_rewards.direct.fill_(True)
        d.spawn(env, torch.tensor([2]), torch.zeros(1, 3), torch.zeros(1, 4))
        assert d.gap_rewards.best[:3].tolist() == [1., 1., 0.]
        assert d.gap_rewards.direct[:3].tolist() == [True, True, False]
