import unittest
import subprocess
import sys

import pytest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from steadybot.entrypoints import universal_queue as queue


class QueueTest(unittest.TestCase):
    def test_handoff(self):
        commands = []
        checks = []

        def fake_run(args, **kwargs):
            if args[1] == "-c":
                checks.append((Path(args[-2]).name, args[-1]))
                return

        def monitor(args, env, log):
            commands.append(args)
            self.assertEqual(env["STEADYBOT_LIVE_PORT"], "8082")
            self.assertEqual(args[args.index("--num-envs") + 1], "16384")
            return Path("logs/mock_run"), False

        with (
            TemporaryDirectory() as folder,
            patch.object(queue.tempfile, "mkdtemp", return_value=folder),
            patch.object(queue.subprocess, "run", side_effect=fake_run),
            patch.object(queue, "monitor", side_effect=monitor),
            patch.object(queue, "release_viewer") as release,
        ):
            queue.main()
        release.assert_called_once_with(Path("logs/mock_run"))
        reach, mix = commands
        self.assertNotIn("--resume", reach)
        self.assertEqual(reach[reach.index("--max-iterations") + 1], "3500")
        self.assertEqual(mix[mix.index("--max-iterations") + 1], "7500")
        self.assertEqual(
            Path(mix[mix.index("--resume") + 1]), Path("logs/mock_run/model_3499.pt")
        )
        self.assertEqual(checks, [("model_3499.pt", "3499"), ("model_10999.pt", "10999")])

    def test_invalid_checkpoint_stops_queue(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(queue.tempfile, "mkdtemp", return_value=folder),
            patch.object(queue, "train", return_value=Path(folder)) as train,
            patch.object(queue, "check_checkpoint", side_effect=ValueError),
            patch.object(queue, "release_viewer") as release,
            self.assertRaises(ValueError),
        ):
            queue.main()
        train.assert_called_once()
        release.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def test_hung_oom(tmp_path):
    script = (
        "import time; print('[INFO] Logging experiment in directory: logs/run'); "
        "print('torch.AcceleratorError: CUDA error: out of memory'); time.sleep(10)"
    )
    assert queue.monitor([sys.executable, "-u", "-c", script], None, tmp_path / "log") == (
        Path("logs/run"), True
    )


def test_nonfatal_warning_then_unrelated_error(tmp_path):
    script = "print('[LIVE] CUDA out of memory'); raise RuntimeError('invalid config')"
    with pytest.raises(subprocess.CalledProcessError):
        queue.monitor([sys.executable, "-c", script], None, tmp_path / "log")


def test_recover_preserves_budget(tmp_path, monkeypatch):
    for step in (6350, 6375):
        (tmp_path / f"model_{step}.pt").touch()
    def check(path, step):
        if step == 6375:
            raise subprocess.CalledProcessError(1, [])
    monkeypatch.setattr(queue, "check_checkpoint", check)
    with (
        patch.object(queue, "release_viewer"),
        patch.object(queue.time, "sleep"),
        patch.object(queue, "launch", side_effect=[(tmp_path, True), (tmp_path, False)]) as launch,
    ):
        queue.train(tmp_path, "jump_mix", "config", 3674, Path("model_6325.pt"))
        assert launch.call_args.args[-2:] == (3649, tmp_path / "model_6350.pt")


def test_bounded_retries(tmp_path):
    with (
        patch.object(queue.time, "sleep"),
        patch.object(queue, "launch", return_value=(None, True)) as launch,
        pytest.raises(RuntimeError, match="retry limit"),
    ):
        queue.train(tmp_path, "jump_mix", "config", 3674, Path("model_6325.pt"))
    assert launch.call_count == 4
    assert launch.call_args.args[-2:] == (3674, Path("model_6325.pt"))


def test_hill_queue(tmp_path, monkeypatch):
    from steadybot.entrypoints import hill_queue as queue

    monkeypatch.chdir(tmp_path)
    Path("logs").mkdir()
    baseline = tmp_path / "old.json"
    baseline.write_text('{"starts":"paired"}')
    calls = []

    def train(folder, stage, config, count, source):
        calls.append((stage, count, source.name))
        return folder

    def evaluate(args, **kwargs):
        Path(args[-1]).write_text(baseline.read_text())

    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "check_checkpoint", lambda *args: None)
    monkeypatch.setattr(queue, "release_viewer", lambda run: None)
    monkeypatch.setattr(queue, "stages", lambda: (3500, 6500))
    monkeypatch.setattr(queue.subprocess, "run", evaluate)
    queue.run_queue(tmp_path / "model_350.pt", baseline)
    assert calls == [
        ("reach_terrain", 1250, "model_350.pt"),
        ("reach_terrain", 1899, "model_1600.pt"),
        ("jump_mix", 6500, "model_3499.pt"),
    ]
    assert list(Path("logs").glob("*/comparison.json"))
    calls.clear()
    queue.run_queue(tmp_path / "model_425.pt", baseline)
    assert calls[0] == ("reach_terrain", 1175, "model_425.pt")
    assert calls[-1] == ("jump_mix", 6500, "model_3499.pt")


def test_resume_reach_preserves_mix_budget(tmp_path, monkeypatch):
    calls = []
    def train(folder, profile, config, count, source):
        calls.append((profile, count, source.name))
        return folder
    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "release_viewer", lambda run: None)
    monkeypatch.setattr(queue, "check_checkpoint", lambda *args: None)
    monkeypatch.setattr(queue.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    queue.main(tmp_path / "model_200.pt")
    assert calls == [("reach_terrain", 3299, "model_200.pt"),
                     ("jump_mix", 7500, "model_3499.pt")]


def test_resume_mixed_stage_only(tmp_path, monkeypatch):
    calls = []
    def train(folder, profile, config, count, source):
        calls.append((profile, count, source.name))
        return folder
    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "check_checkpoint", lambda *args: None)
    monkeypatch.setattr(queue.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    queue.main(tmp_path / "model_3600.pt")
    assert calls == [("jump_mix", 7399, "model_3600.pt")]
