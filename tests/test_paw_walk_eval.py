"""Paired CPU Walk checks using short episodes and synthetic outcome traces."""
import json

import numpy as np
import pytest
import torch

from scripts import evaluate_paw_walk as walk


def _trace():
    data = {field: np.zeros((walk.STEPS, 4), dtype=bool if field == "fall" else float)
            for field in walk.FIELDS}
    data["vx"][:walk.HZ] = 100
    data["vx"][walk.HZ:] = [.1, .2, .3, .4]
    data["y"][-1] = [-.1, .2, .3, -.4]
    data["yaw"][-1] = [-10, -20, 30, 40]
    data["tilt"][:] = [3., 0., 4., 0.]
    data["rocking"][:] = [1., 2., 1., 2.]
    return data


def test_paired_metrics_exclude_resets_and_keep_speed_groups():
    data, baseline = _trace(), _trace()
    data["fall"][10, 1] = True
    baseline["fall"][20, 2:] = True
    low, high, both = walk.summarize(data, baseline)
    assert low["command_m_s"] == .12 and high["command_m_s"] == .22
    assert low["survived"] == 2 and high["survived"] == 1
    assert low["survivors"]["mean_signed_final_y_m"] == pytest.approx(.1)
    assert low["survivors"]["mean_absolute_y_m"] == pytest.approx(.2 / walk.STEPS)
    assert low["survivors"]["rms_body_tilt_deg"] == pytest.approx((25 / 2) ** .5)
    assert high["survivors"]["speed_x_after_1s_m_s"] == pytest.approx(.4)
    assert high["paired_survived"] == 0 and high["paired_baseline"] is None
    assert both["baseline_survived"] == 2 and both["paired_survived"] == 1
    assert both["paired_current"]["mean_absolute_final_y_m"] == .1
    assert both["paired_current"]["mean_absolute_final_yaw_deg"] == 10
    assert both["paired_current"]["rms_body_rock_rad_s"] == 1
    assert both["paired_baseline"] == both["paired_current"]
    json.dumps([low, high, both], allow_nan=False)


def test_walk_requires_alternating_steps_and_forward_progress_after_ramp():
    data, baseline = _trace(), _trace()
    data["vx"][walk.HZ:] = [.08, .20, .05, .26]
    data["x"][-1] = [.6, 2., .5, 2.6]
    counts = np.zeros_like(data["vx"], dtype=np.int32)
    counts[walk.HZ - 1:] = 3  # Ignore the first second of the trial.
    counts[-1] += [18, 17, 18, 27]
    data["step_count"] = counts
    baseline["fall"][10, 3] = True
    low, high, both = walk.summarize(data, baseline)
    assert low["survivors"]["walking_count"] == 1
    assert high["survivors"]["walking_count"] == 1
    assert both["survivors"]["median_final_x_m"] == pytest.approx(1.3)
    assert both["survivors"]["mean_absolute_speed_error_m_s"] == pytest.approx((.04 + .02 + .07 + .04) / 4)
    assert both["paired_current"]["steps_s"] == pytest.approx(53 / 27)
    assert both["paired_current"]["walking_count"] == 1
    assert "steps_s" not in both["paired_baseline"]
    assert "walking_count" not in both["paired_baseline"]


def test_paired_baseline_checks_initial_packet_and_length(tmp_path):
    path = tmp_path / "baseline.npz"
    initial = np.zeros((4, 20))
    data = _trace()
    np.savez(path, initial=initial, **data)
    assert set(walk._baseline(path, initial)) == set(walk.FIELDS)
    data["step_count"] = np.zeros_like(data["vx"], dtype=np.int32)
    np.savez(path, initial=initial, **data)
    np.testing.assert_array_equal(walk._baseline(path, initial)["step_count"], data["step_count"])
    with pytest.raises(ValueError, match="different initial"):
        walk._baseline(path, initial + .001)
    data["vx"] = data["vx"][:-1]
    np.savez(path, initial=initial, **data)
    with pytest.raises(ValueError, match="one baseline sample"):
        walk._baseline(path, initial)


def test_paired_walk_starts_are_reproducible():
    cfg = walk.profile()
    cfg.update(num_envs=4)
    cfg["curriculum"]["stand_fraction"] = 0.
    env = walk.PawEnv(cfg, "cpu", 775)
    assert env.minimal_worlds.any()
    obs, first = walk._reset(env)
    assert not env.minimal_worlds.any()
    repeat, second = walk._reset(env)
    np.testing.assert_array_equal(first, second)
    torch.testing.assert_close(obs["actor"], repeat["actor"], atol=0, rtol=0)
    for _ in range(25):
        env.step(torch.zeros(4, 6))
    torch.testing.assert_close(env.command_used[:, 0], torch.tensor([.12, .22, .12, .22]))
    torch.testing.assert_close(env.assist, torch.full((4,), env.assistance))
