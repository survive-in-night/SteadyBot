import pytest
import torch
from steadybot.training.mjlab_pipeline.jump_probe import advance
from steadybot.training.mjlab_pipeline.jump_imitation import posture_losses


def test_solo_gate():
    good = dict(trials=128, lift=96, landed=77)
    report = dict(stationary=good, moving=good)
    gate = advance({}, 3900, report)
    assert advance(gate, 3900, report) == gate
    assert advance(gate, 4100, report)["level"] == 4
    for bad in (dict(lift=95), dict(landed=76)):
        assert (
            advance(gate, 4000, dict(report, moving=dict(good, **bad)))["streak"] == 0
        )
    with pytest.raises(ValueError):
        advance(gate, 4000, dict(report, moving=dict(good, trials=127)))
    for i in range(4000, 4800, 100):
        gate = advance(gate, i, report)
        assert gate["level"] == max(0, 4 - (i - 3800) // 200)


def test_push_gradient_independent_of_preload_count():
    def gradient(n, gain):
        x = torch.zeros(n, 8, requires_grad=True)
        phase = torch.ones(n) * gain
        phase[-1] *= -1
        loss, _ = posture_losses(
            x,
            torch.ones(n, 4),
            torch.zeros(n, 1),
            torch.zeros(n),
            phase,
            torch.zeros(n, 1),
            torch.ones(2, 4),
            0.14,
            torch.zeros(n),
        )
        loss.backward()
        return x.grad[-1, 0].item()

    assert gradient(2, 0.8) == gradient(128, 0.8) < 0
    assert gradient(2, 0.4) == gradient(128, 0.8) / 2
    assert gradient(2, 0) == 0


def test_checkpoint_runs_solo_trial_once(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace as NS
    from steadybot.training.mjlab_pipeline.runner import SteadyBotOnPolicyRunner

    runner = SteadyBotOnPolicyRunner.__new__(SteadyBotOnPolicyRunner)
    runner._steadybot_training_env = NS(unwrapped=NS())
    runner.jump = {"universal": True}
    runner.terrain = False
    runner.live_bridge = None
    runner.current_learning_iteration = 4000
    im = NS(
        combined=True, gate=dict(iteration=3900, streak=1), guide=NS(jump_factor=0.8)
    )
    runner.alg = NS(imitation=im)
    (tmp_path / "provenance.json").touch()
    calls = []

    def probe(args, **kwargs):
        calls.append(args)
        row = dict(trials=128, lift=100, landed=90)
        Path(args[-1]).write_text(json.dumps(dict(stationary=row, moving=row)))

    monkeypatch.setattr("subprocess.run", probe)
    runner._save_snapshot = lambda path, infos=None: Path(path).write_text(
        str(im.guide.jump_factor)
    )
    for _ in range(2):
        runner.save(str(tmp_path / "model_4000.pt"))
    assert len(calls) == 1
    assert (tmp_path / "latest.pt").read_text() == "0.6"
