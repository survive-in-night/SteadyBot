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
