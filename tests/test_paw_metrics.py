from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest

from steadybot.training.mjlab_pipeline import paw_metrics as metrics


def _append(path, *rows):
    with path.open("ab") as stream:
        for row in rows:
            stream.write(json.dumps(row).encode() + b"\n")


@pytest.mark.parametrize("absolute", [True, False])
def test_resumed_history_excludes_updates_after_checkpoint(tmp_path, monkeypatch, absolute):
    monkeypatch.setattr(metrics, "_ROOT", tmp_path)
    parent = tmp_path / "previous"
    parent.mkdir()
    _append(parent / "metrics.jsonl", *({"iteration": i} for i in range(1, 200)))
    checkpoint = parent / "model_170.pt"
    path = checkpoint if absolute else checkpoint.relative_to(tmp_path)
    (tmp_path / "training.json").write_text(json.dumps({"resume": str(path)}))
    history = metrics._History(tmp_path)
    history.poll()
    assert len(history.rows) == 150
    assert history.rows[-1]["iteration"] == 170
    _append(tmp_path / "metrics.jsonl", {"iteration": 171, "mean_reward": .1})
    history.poll()
    history.poll()
    assert history.rows[-1]["mean_reward"] == .1
    assert [r["iteration"] for r in history.rows] == list(range(22, 172))


def test_reader_handles_partial_line_and_late_configuration(tmp_path):
    history = metrics._History(tmp_path)
    history.poll()
    assert not history.rows
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'bad line\n[]\n{"iteration":1}\r\n{"iteration":')
    (tmp_path / "training.json").write_text('{"resume":')
    history.poll()
    assert history.rows[-1]["iteration"] == 1
    with path.open("ab") as stream:
        stream.write(b"2}\n")
    history.poll()
    (tmp_path / "training.json").write_text('{"resume":null}')
    history.poll()
    assert [r["iteration"] for r in history.rows] == [1, 2]
    path.write_bytes(b'{"iteration":3}\n')
    history.poll()
    assert [r["iteration"] for r in history.rows] == [3]


def test_slow_target_metrics_and_kl_adjustment():
    row = dict(iteration=2_825, walk_fraction=.85, assistance=.71, next_assistance=.70,
               walk_minimal_fraction=.20, walk_minimal_assist=.10, walk_regular_assist=.51,
               walk_slow_fraction=.30, walk_slow_forward_m_s=.18, walk_slow_command_m_s=.19,
               walk_slow_assist=.08, walk_slow_steps_s=3.48, lr=1e-5, next_lr=8.5e-6,
               lr_scale=.60, next_lr_scale=.51, policy_kl=.024, optimizer_steps=256, kl_stopped=True)
    summary = metrics._summary(row)
    assert "Global assistance before speed-dependent limits · 71.0% → 70.0% next update" in summary
    assert "Regular** · 80.0% of Walk samples · actual assistance 51.0%" in summary
    assert "Slow targets · both groups** · 30.0% of Walk samples · actual assistance 8.0%" in summary
    assert "Forward 0.180 / requested 0.190 m/s · 3.48 steps/s" in summary
    assert "Slow targets" not in metrics._summary(dict(row, walk_slow_fraction=0.))
    cfg = dict(minibatches=256, epochs=4)
    optimization = metrics._optimization(row, cfg)
    assert "1/4 full epochs" in optimization and "KL stop" in optimization
    assert "LR 1.000e-05 (×0.600) → 8.500e-06 (×0.510) next update" in optimization
    assert "KL 0.024000" in optimization
    assert "KL stop" not in metrics._optimization(dict(row, kl_stopped=False), cfg)


def test_panel_reports_completed_epochs_and_walk_metrics(tmp_path):
    gui = SimpleNamespace(
        add_folder=lambda name, expand_by_default: nullcontext(),
        add_markdown=lambda content: SimpleNamespace(content=content),
        add_uplot=lambda data, series, **kw: SimpleNamespace(data=data, visible=True),
    )
    panel = metrics.MetricsPanel(SimpleNamespace(gui=gui), tmp_path)
    frame = {"iteration": np.array(3), "total_steps": np.array(1_500)}
    panel.update(frame)
    assert "Waiting" in panel.summary.content
    (tmp_path / "training.json").write_text('{"epochs":4,"minibatches":256,"iterations":10000}')
    path = tmp_path / "metrics.jsonl"
    row = dict(forward_m_s=.03, command_m_s=.125, mean_reward=.05, policy_kl=.004,
               surrogate=-.0001, velocity_loss=.008, both_supported=.7, episodes=48, timeouts=38,
               optimizer_steps=768, walk_fraction=.825, walk_forward_m_s=.06, walk_command_m_s=.14,
               walk_steps_s=1.5, walk_single_support=.36, walk_slip_m_s=.002, walk_assist=.7,
               walk_rock_rad_s=.87)
    _append(path, dict(row, iteration=1), dict(row, iteration=2))
    panel.update(frame)
    assert "next 4" in panel.progress.content
    assert "3/4 full epochs" in panel.optimization.content
    assert "10 falls" in panel.summary.content
    assert "82.5%" in panel.summary.content and "1.50 alternating" in panel.summary.content
    assert "70.0% of reference" in panel.summary.content and "0.8700 rad/s" in panel.summary.content
    assert len(panel.plots) == 7
    _append(path, dict(row, iteration=3, walk_assist=0))
    panel.update(frame)
    assert "0.0% of reference" in panel.summary.content
    for chart in panel.plots.values():
        np.testing.assert_array_equal(chart.data[0], [1, 2, 3])
    # A resumed run can start with historical rows that predate the new metrics.
    new = dict(row, walk_correction=.47, walk_overspeed_fraction=.125, walk_overspeed_m_s=.0143)
    _append(path, dict(new, iteration=4), dict(new, iteration=5, walk_assist=.64))
    panel.update({"iteration": np.array(5), "total_steps": np.array(2_500)})
    assert "policy scale 47.0%" in panel.summary.content
    assert "0.0143 m/s" in panel.summary.content and "12.5% of Walk steps" in panel.summary.content
    weights = panel.plots["Walk · control weights"].data
    np.testing.assert_array_equal(weights[0], [4, 5])
    np.testing.assert_allclose(weights[1], [.7, .64])
    np.testing.assert_allclose(weights[2], [.47, .47])
    assert len(panel.plots) == 9
    assert "imitation" not in panel.optimization.content
    imitation = dict(new, imitation_loss=.00073, hip_imitation=.02, knee_imitation=.03,
                     roll_imitation=.04, walk_minimal_fraction=.25, walk_minimal_assist=.1,
                     walk_regular_assist=.9, next_assistance=.88, walk_minimal_forward_m_s=.08,
                     walk_minimal_command_m_s=.12, walk_minimal_steps_s=1.25,
                     walk_regular_forward_m_s=.16, walk_regular_command_m_s=.17, walk_regular_steps_s=2.)
    _append(path, dict(imitation, iteration=6), dict(imitation, iteration=7, imitation_loss=.00061))
    panel.update({"iteration": np.array(7), "total_steps": np.array(3_500)})
    text = panel.summary.content
    assert "25.0% of Walk samples" in text
    assert "actual assistance 10.0%" in text and "actual assistance 90.0%" in text
    assert "scheduled for next update · 88.0%" in text
    assert "Forward 0.080 / requested 0.120 m/s · 1.25 steps/s" in text
    assert "Forward 0.160 / requested 0.170 m/s · 2.00 steps/s" in text
    assert "Weighted imitation loss** 0.000610" in panel.optimization.content
    assert "hip 0.020000 · knee 0.030000 · roll 0.040000" in panel.optimization.content
    np.testing.assert_array_equal(panel.plots["Weighted imitation loss"].data[0], [6, 7])
    np.testing.assert_allclose(panel.plots["Walk · actual assistance"].data[1:], [[.1, .1], [.9, .9]])
    path.write_bytes(b"")
    panel.update(frame)
    assert "Waiting" in panel.summary.content
    assert all(not chart.visible for chart in panel.plots.values())
