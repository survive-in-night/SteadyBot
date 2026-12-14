"""Offline smoke tests for the saved take, script API and timing."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import trimesh

from . import robot
from .engine import ROOT
from .scenarios import eight, length, square, turns
from .takes import normalize, screen_vector, script_vector


class StudioTests(unittest.TestCase):
    def test_arrow_length(self):
        run = vars(length)
        np.testing.assert_allclose(script_vector(run, 9), [1.9, 0])
        np.testing.assert_allclose(script_vector(run, 6), [1, 0])
        np.testing.assert_allclose(script_vector(run, 14), [0.3, 0])
        np.testing.assert_allclose(
            script_vector({"command": length.command}, 9), [1, 0]
        )
        with self.assertRaises(ValueError):
            normalize([1, 0], limit=float("nan"))

    def test_legacy_recording(self):
        folder = ROOT / "studio/demo"
        model = mj.MjModel.from_binary_path(str(folder / "world.mjb"))
        with patch.object(robot, "available", return_value=[]):
            old = robot.Robot.replay(folder, model)
        self.assertEqual(old.version, "legacy_v1")
        self.assertEqual(set(old.meshes), set(robot.LEGACY.values()))
        self.assertEqual(sum(len(rows) for rows in old.meshes.values()), 51616 * 3)

    def test_custom_robot_and_independent_snapshot(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copytree(robot.PROFILES / "physics", path / "original")
            with patch.object(robot, "PROFILES", path):
                folder = robot.duplicate("original", "sample")
                with self.assertRaises(ValueError):
                    robot.duplicate("original", "sample")
                self.assertTrue((folder / "parts").is_dir())
                trimesh.creation.box([100, 200, 300]).export(folder / "parts/base.stl")
                doc = robot.read_json(folder / "robot.json")
                doc.update(scale=0.001, colors={"base": "#ff0000"})
                (folder / "robot.json").write_text(json.dumps(doc))
                profile = robot.Profile("sample")
                model = profile.validate()
                custom = profile.resolve(model)
                self.assertEqual(len(custom.meshes["base"]), 36)
                np.testing.assert_allclose(
                    np.ptp(custom.meshes["base"][:, :3], axis=0), [0.1, 0.2, 0.3]
                )
                self.assertTrue((custom.meshes["base"][:, 6:] == [1, 0, 0]).all())
                custom.save(path)
                profile.doc["wheels"][0] = "missing"
                with self.assertRaisesRegex(ValueError, "missing"):
                    profile.resolve(model)
            # The custom profile no longer exists in the active registry.
            copy = robot.Robot.replay(path, model)
            self.assertEqual(copy.version, "sample")
            for name, vertices in custom.meshes.items():
                np.testing.assert_array_equal(copy.meshes[name], vertices)

    def test_controls(self):
        np.testing.assert_allclose(screen_vector(1, 0, -np.pi / 2), [1, 0], atol=1e-8)
        np.testing.assert_allclose(screen_vector(0, 1, 0), [-1, 0])
        self.assertAlmostEqual(np.linalg.norm(normalize([1, 1])), 1)
        self.assertAlmostEqual(np.linalg.norm(normalize([0, 0.25])), 0.25)
        with self.assertRaises(ValueError):
            normalize([np.nan, 1])

    def test_scripts(self):
        for script in [turns, square, eight]:
            for i in range(script.DURATION * 50):
                t = i / 50
                self.assertLessEqual(
                    np.linalg.norm(normalize(script.command(t))), 1.00001
                )
                self.assertGreater(script.camera(t)[2], 0)

    def test_demo(self):
        folder = ROOT / "studio/demo"
        with np.load(folder / "frames.npz") as data:
            a = data["frames"]
            dt = float(data["dt"])
        self.assertEqual(len(a), 600)
        self.assertFalse(a[:, -9].any())
        np.testing.assert_allclose(
            a[:, 33:35], [turns.command(i * dt) for i in range(len(a))]
        )
        np.testing.assert_allclose(
            a[:, 35:38], [turns.camera(i * dt) for i in range(len(a))]
        )
        # Reconstruct the world direction from the actual local policy input.
        w, x, y, z = a[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v = (a[:, 29] + 1j * a[:, 30]) * np.exp(1j * yaw)
        np.testing.assert_allclose(v, a[:, 33] + 1j * a[:, 34], atol=2e-5)
        times = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                str(folder / "film.mp4"),
            ]
        )
        np.testing.assert_allclose(
            np.sort(np.fromstring(times, sep="\n")), np.arange(len(a)) * dt
        )


if __name__ == "__main__":
    unittest.main()
