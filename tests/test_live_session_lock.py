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
