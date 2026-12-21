import json
from pathlib import Path

import torch

from steadybot.training.mjlab_pipeline.terrain_drive import (
    TerrainDrive,
    terrain_factors,
)
from steadybot.training.mjlab_pipeline.mit import terrain_wheel_upgrade
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay

CFG = json.loads(Path("modes/universal_c/reach_terrain.json").read_text())["jump"][
    "universal"
]["terrain_drive"]


def test_grade_and_height_are_independent():
    samples = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.05, 0.0, -0.05, 0.0],
            [-0.05, 0.0, 0.05, 0.0],
            [0.0, 0.05, 0.0, -0.05],
            [-0.04, 0.0, -0.04, 0.0],
        ]
    )
    grade, height = terrain_factors(
        samples, torch.zeros(5), torch.tensor([[1.0, 0.0]]), 0.15, CFG
    )
    torch.testing.assert_close(grade, torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(height, torch.tensor([1.0, 0.2, 0.2, 0.2, 0.2]))


def test_climb_and_slip():
    d = TerrainDrive(torch.zeros(1), CFG)
    unit = torch.tensor([[1.0, 0.0]])

    def step(x=0.0, z=0.0, omega=0.0, active=True, aligned=True, contact=(True, True)):
        return d.step(
            0.02,
            torch.tensor([[[x, 0.0, z], [x, 0.0, z]]]),
            torch.tensor([z]),
            unit,
            unit,
            torch.tensor([[omega, 0.0]]),
            torch.tensor([contact]),
            torch.tensor([active]),
            torch.tensor([aligned]),
            torch.tensor([False]),
        )

    assert step()[0] == 0
    assert step(0.01, 0.005)[0] > 0
    assert step()[0] == 0
    assert step(0.01, 0.005)[0] == 0
    d.reset([0])
    assert step(0.1, 0.05)[0] == 0
    for _ in range(12):
        assert step(omega=10.0)[1] == 0
    for _ in range(10):
        cost = step(omega=10.0)[1]
    assert cost > 0
    assert step(omega=10.0, contact=(False, True))[1] == 0
    for _ in range(110):
        assert step(omega=10.0, aligned=False)[1] == 0
    for _ in range(105):
        cost = step()[1]
    assert cost == CFG["stuck"]
    assert step(active=False)[1] == 0
    d.reset([0])
    assert step()[1] == 0


def test_legacy_terrain_upgrade_preserves_supply_and_leg_gains():
    profile = load_overlay(Path("modes/universal_c/terrain_training.json"))["actuator"][
        "mit_mode"
    ]
    old = {**profile, "wheel": {"kt_nm_a": 0.11}}
    assert not terrain_wheel_upgrade(old, profile)
    profile = {**profile, "wheel": {"kt_nm_a": .45, "torque_limit_nm": 3.2}}
    assert terrain_wheel_upgrade(old, profile)
    assert not terrain_wheel_upgrade(old, {**profile, "voltage_v": 48})
    assert not terrain_wheel_upgrade(
        old, {**profile, "knee": {**profile["knee"], "kp": 18}}
    )


def test_uphill_rollback_grace_and_reset():
    d = TerrainDrive(torch.zeros(1), CFG)
    unit = torch.tensor([[1., 0.]])
    pos = torch.zeros(1, 2, 3)
    on = torch.ones(1, dtype=torch.bool)

    def back(grade=1., active=True):
        pos[:, :, 0] -= .006
        d.step(.02, pos, torch.zeros(1), unit, unit, torch.full((1, 2), -4.),
               on[:, None].expand(-1, 2), on & active, on, ~on, torch.tensor([grade]))
        return d.rollback_cost.item()

    for _ in range(13):
        assert back() == 0
    assert back() > 0
    assert d.stuck_time.item() == 0
    assert d.climb_delay.item() > .2
    assert back(grade=0.) == 0
    assert d.climb_delay.item() == 0
    for _ in range(40):
        back()
    assert d.rollback_cost.item() > 3.9
    assert abs(d.climb_delay.item() - .8) < 1e-6
    assert back(active=False) == 0
    d.reset([0])
    assert back() == 0


def test_gravity_credit_requires_progress_support_and_uphill_torque():
    from steadybot.training.mjlab_pipeline.terrain_drive import gravity_credit
    tau = torch.tensor([.2, 3.2, -.2, .2, .2, .2])
    slope = torch.tensor([.2, .2, .2, -.2, .2, .2])
    climb = torch.tensor([1., 1., 1., 1., 0., 1.])
    support = torch.ones(6, 2, dtype=torch.bool)
    support[-1, 0] = False
    result = gravity_credit(tau[:, None].expand(-1, 2), slope, climb, support, 1.59, 4.)
    torch.testing.assert_close(result, torch.tensor([.25, .25, 0., 0., 0., 0.]))


def test_dual_support_requires_new_elevation():
    drive = TerrainDrive(torch.zeros(1), dict(CFG, dual_support=1.))
    unit = torch.tensor([[1., 0.]])

    def step(x, z, right=True):
        drive.step(.02, torch.tensor([[[x, 0., z]] * 2]), torch.tensor([z]), unit, unit,
                   torch.zeros(1, 2), torch.tensor([[True, right]]), torch.tensor([True]),
                   torch.tensor([True]), torch.tensor([False]), grade=torch.ones(1))
        return drive.support_gain.item()

    assert step(0., 0.) == 0
    assert step(.01, .005) > 0
    assert step(.02, .005) == 0
    assert step(.03, .01, False) < 0
