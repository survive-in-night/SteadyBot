from pathlib import Path
from types import SimpleNamespace

import mjlab.tasks
import pytest
import torch

from steadybot.training.mjlab_pipeline.actions import SteadyBotTorqueAction as Action, SteadyBotTorqueActionCfg
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
from steadybot.training.mjlab_pipeline.mit import check_mode, initialize, validate_profile


def profile():
    return load_overlay(Path("modes/stand_mit/training.json"))["actuator"]["mit_mode"]


def fixture(worlds=3, device="cpu"):
    cfg = SteadyBotTorqueActionCfg(entity_name="robot", mit_mode=profile(), delay_steps=1)
    def zeros(*shape):
        return torch.zeros(*shape, device=device)
    data = SimpleNamespace(joint_pos=zeros(worlds, 8), joint_vel=zeros(worlds, 8))
    ids = torch.arange(7, device=device)
    term = SimpleNamespace(
        cfg=cfg, device=device, num_envs=worlds, _target_ids=ids, _active_indices=ids,
        _active_limits=torch.tensor(cfg.torque_limits_nm[:7], device=device)[None],
        _speed_limits=torch.tensor(cfg.no_load_speed_rad_s, device=device)[None],
        _delay=zeros(4, worlds, 8), _delay_index=0,
        _raw_actions=zeros(worlds, 8), _applied_normalized=zeros(worlds, 8),
        delay_jitter_steps=torch.arange(worlds, device=device) % 3,
        _env=SimpleNamespace(physics_dt=.002),
        _entity=SimpleNamespace(data=data, set_joint_effort_target=lambda *a, **k: None))
    for name in ("_applied_torque", "_previous_target_sign", "_backlash_remaining", "_delivered_torque"):
        setattr(term, name, zeros(worlds, 7))
    for name in ("strength_scale", "battery_scale", "thermal_scale", "response_time_scale"):
        setattr(term, name, zeros(worlds, 1) + 1)
    term._push_command = lambda: Action._push_command(term)
    term._apply_reference = lambda: Action._apply_reference(term)
    initialize(term)
    return term


def test_delay_limits_and_feedback():
    t = fixture()
    t._raw_actions.fill_(1)
    for step in range(4):
        Action.apply_actions(t)
        assert (t.mit_diag[:, 0, 0] > 0).tolist() == [step > n for n in range(3)]
    torch.testing.assert_close(t.mit_diag[0, :4, 0].rad2deg(), torch.tensor([30., 26., 0., 10.]))
    assert t.mit_diag[0, 2, 2].item() == pytest.approx(2.2)
    assert t.mit_diag[0, 0, 3] == 1
    t._entity.data.joint_pos[:, 0] = t.mit_diag[:, 0, 0]
    t._entity.data.joint_vel[:, 0] = 1.
    Action.apply_actions(t)
    torch.testing.assert_close(t.mit_diag[:, 0, 2], torch.full((3,), -.4))
    t._entity.data.joint_vel[:, 1] = 35.
    t.mit_params[0, 4] = .01
    Action.apply_actions(t)
    assert t._applied_torque[:, 0].abs().max() <= .01
    assert t._applied_torque[:, 1].abs().max() == 0
    Action.reset(t, torch.tensor([1]))
    assert not t._delay[:, 1].any() and t._delay[:, 0].any()


def test_mode_isolation():
    cfg = profile()
    check_mode({}, None)
    saved = {"infos": {"control_mode": "mit_mode", "mit_mode": cfg}}
    check_mode(saved, cfg)
    with pytest.raises(ValueError):
        check_mode(saved, None)
    with pytest.raises(ValueError):
        check_mode({}, cfg)
    with pytest.raises(ValueError):
        validate_profile(dict(cfg, current_limit_a=-1))


def test_restore_displaced_joint():
    t = fixture()
    t._entity.data.joint_pos[:, 0] = .12
    for _ in range(1000):
        Action.apply_actions(t)
        # Synthetic load with joint-side inertia of 0.01 kg m².
        d = t._entity.data
        d.joint_vel[:, 0] += .002 * t._delivered_torque[:, 0] / .01
        d.joint_pos[:, 0] += .002 * d.joint_vel[:, 0]
    assert d.joint_pos[:, 0].abs().max() < .01
