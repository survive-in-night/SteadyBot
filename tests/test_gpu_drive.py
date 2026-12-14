from types import SimpleNamespace

import pytest
import mjlab.tasks
import torch
import warp as wp

from steadybot.training.mjlab_pipeline.actions import SteadyBotTorqueAction, SteadyBotTorqueActionCfg
from steadybot.training.mjlab_pipeline.drive_kernel import apply_drive, posture_rewards


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mit", [False, True])
def test_drive_and_posture_match_reference(mit):
    wp.init()
    device = "cuda"
    worlds = 256
    data = SimpleNamespace(joint_pos=torch.randn(worlds, 8, device=device),
                           joint_vel=torch.randn(worlds, 8, device=device))
    entity = SimpleNamespace(data=data, set_joint_effort_target=lambda *args, **kwargs: None)
    term = SimpleNamespace(cfg=SteadyBotTorqueActionCfg(entity_name="robot"), device=device,
                           num_envs=worlds, _entity=entity, _env=SimpleNamespace(physics_dt=.002),
                           _target_ids=torch.arange(7, device=device), _active_indices=torch.arange(7, device=device),
                           _active_limits=torch.rand(1, 7, device=device) + .1,
                           _speed_limits=torch.rand(1, 7, device=device) + 1,
                           _delay=torch.randn(2, worlds, 8, device=device),
                           delay_jitter_steps=torch.randint(2, (worlds,), device=device))
    for name in ("battery_scale", "thermal_scale", "strength_scale", "response_time_scale"):
        setattr(term, name, torch.rand(worlds, 1, device=device) + .5)
    if mit:
        from pathlib import Path
        from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
        from steadybot.training.mjlab_pipeline.mit import initialize
        term.cfg.mit_mode = load_overlay(Path("modes/stand_mit/training.json"))["actuator"]["mit_mode"]
        initialize(term)
    reference = SimpleNamespace(**vars(term))
    if mit:
        initialize(reference)
    fields = ("_previous_target_sign", "_backlash_remaining", "_applied_torque", "_delivered_torque", "_applied_normalized")
    for item in (reference, term):
        for field in fields:
            setattr(item, field, torch.zeros(worlds, 8 if field == "_applied_normalized" else 7, device=device))
    for step in range(20):
        term._delay_index = reference._delay_index = step % 2
        data.joint_vel.normal_()
        term._delay.normal_()
        SteadyBotTorqueAction._apply_reference(reference)
        apply_drive(term)
        if mit:
            torch.testing.assert_close(term.mit_diag, reference.mit_diag, atol=2e-6, rtol=1e-5)
        for field in fields:
            torch.testing.assert_close(getattr(term, field), getattr(reference, field), atol=2e-6, rtol=1e-5)
    gravity = torch.randn(worlds, 3, device=device)
    actual = posture_rewards(gravity, data.joint_pos)
    gravity[:, 2] += 1
    torch.testing.assert_close(actual[0], gravity.square().sum(1))
    torch.testing.assert_close(actual[2], (data.joint_pos[:, :2] - data.joint_pos[:, 4:6]).square().sum(1))


def test_batched_terrain_streams_match_individual_cells():
    from steadybot.training.mjlab_pipeline.world_rng import uniform_batch
    env = SimpleNamespace(device="cpu", cfg=SimpleNamespace(seed=42))
    ids = torch.tensor([3, 5, 177])
    counters = torch.tensor([1, 21, 33])
    salts = 512 + 3 * torch.arange(16)
    expected = torch.stack([uniform_batch(env, ids, counters, int(salt), .002, .018)
                            for salt in salts], dim=1)
    actual = uniform_batch(env, ids.repeat_interleave(16), counters.repeat_interleave(16),
                           salts.repeat(len(ids)), .002, .018)
    assert torch.equal(actual.reshape_as(expected), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reset_random_values_match_cpu():
    from steadybot.training.mjlab_pipeline.world_rng import uniform_batch
    wp.init()
    env = SimpleNamespace(device="cpu", cfg=SimpleNamespace(seed=42))
    ids = torch.arange(16384)[::3]
    counters = ids * 73
    expected = uniform_batch(env, ids, counters, 710, -3., 3.)
    env.device = "cuda"
    actual = uniform_batch(env, ids.cuda(), counters.cuda(), 710, -3., 3.)
    assert torch.equal(actual.cpu(), expected)
