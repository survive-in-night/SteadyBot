from unittest.mock import Mock

import pytest

from steadybot.training.mjlab_pipeline.live_bridge import LiveTrainingBridge


def test_locked_session_does_not_stop_training(capsys):
    bridge = object.__new__(LiveTrainingBridge)
    bridge._publish_session = Mock(side_effect=[PermissionError("locked")] * 3 + [None])
    with pytest.raises(PermissionError):
        bridge._write_session("starting")
    bridge._write_session("running")
    bridge._write_session("running")
    assert capsys.readouterr().err.count("locked") == 1
    bridge._write_session("running")
    assert not bridge._session_blocked


def test_locked_session_does_not_mask_training_fault():
    bridge = object.__new__(LiveTrainingBridge)
    bridge._publish_session = Mock(side_effect=PermissionError("locked"))
    bridge._write_session("fault", fault="original error")
    bridge._publish_session.assert_called_once_with("fault", fault="original error")


def test_recover_telemetry_without_replaying_physics(monkeypatch):
    from steadybot.training.mjlab_pipeline import live_bridge as live
    env = Mock()
    env.step.return_value = (1, 2, 3, 4)
    sink = Mock()
    sink.after_step.side_effect = [KeyError("stand_warmup"), None]
    monkeypatch.setattr(live, "LiveTrainingBridge", Mock(side_effect=[OSError("locked"), sink]))
    bridge = live.ResilientLiveBridge(env, "logs", None)
    proxy = live.LiveVecEnvProxy(env, bridge)
    for _ in range(2):
        bridge.retry_at = 0
        assert proxy.step(None) == (1, 2, 3, 4)
    assert env.step.call_count == 2
    sink.ensure_viewer.assert_called_once()
    env.step.side_effect = ValueError("physics")
    with pytest.raises(ValueError, match="physics"):
        proxy.step(None)
    sink.close.side_effect = OSError("disk")
    bridge.close(fault="physics")
    sink._write_session.assert_called_once_with("fault", fault="physics")


def test_viewer_relaunch_and_backoff(monkeypatch):
    from steadybot.training.mjlab_pipeline import live_bridge as live
    b = object.__new__(LiveTrainingBridge)
    b._writer = Mock()
    b._viewer = Mock(returncode=1)
    b._viewer.poll.return_value = 1
    b._viewer_check = 0.
    b._viewer_backoff = 1.
    b._closed = b._session_blocked = False
    b._write_session = Mock()
    b._launch_viewer = Mock()
    b.ensure_viewer()
    b.ensure_viewer()
    b._launch_viewer.assert_called_once()
    assert b._viewer_backoff == 2
    b._viewer_check = 0
    b._viewer = Mock()
    b._viewer.poll.return_value = None
    b.ensure_viewer()
    b._launch_viewer.assert_called_once()
    b._closed = True
    b._viewer_check = 0
    b._viewer = None
    b.ensure_viewer()
    b._launch_viewer.assert_called_once()
