import unittest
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
            commands.append(args)
            self.assertEqual(kwargs["env"]["STEADYBOT_LIVE_PORT"], "8082")
            kwargs["stdout"].write(
                "[INFO] Logging experiment in directory: logs/mock_run\n"
            )

        with (
            TemporaryDirectory() as folder,
            patch.object(queue.tempfile, "mkdtemp", return_value=folder),
            patch.object(queue.subprocess, "run", side_effect=fake_run),
            patch.object(queue, "release_viewer") as release,
        ):
            queue.main()
        release.assert_called_once_with(Path("logs/mock_run"))
        reach, mix = commands
        self.assertNotIn("--resume", reach)
        self.assertEqual(reach[reach.index("--max-iterations") + 1], "3500")
        self.assertEqual(mix[mix.index("--max-iterations") + 1], "6500")
        self.assertEqual(
            Path(mix[mix.index("--resume") + 1]), Path("logs/mock_run/model_3499.pt")
        )
        self.assertEqual(checks, [("model_3499.pt", "3499"), ("model_9999.pt", "9999")])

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
                     ("jump_mix", 6500, "model_3499.pt")]


def test_resume_mixed_stage_only(tmp_path, monkeypatch):
    calls = []
    def train(folder, profile, config, count, source):
        calls.append((profile, count, source.name))
        return folder
    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "check_checkpoint", lambda *args: None)
    monkeypatch.setattr(queue.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    queue.main(tmp_path / "model_3600.pt")
    assert calls == [("jump_mix", 6399, "model_3600.pt")]
