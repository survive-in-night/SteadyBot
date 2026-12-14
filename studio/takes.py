"""One row per control step. Re-render a take without starting MJLab."""

import json
import shutil
import subprocess
from datetime import datetime

import mujoco as mj
import numpy as np

from .robot import Robot
from .scene import Scene

CAMERAS = {
    "side": (-1.571, 0.39, 1.58),
    "orbit": (-1.04, 0.59, 1.75),
    "top": (-1.571, 1.53, 3.8),
    "low": (-1.92, 0.17, 1.39),
}
SIZES = {"1080p": (1920, 1080), "shorts": (1080, 1920), "720p": (1280, 720)}


def normalize(value, limit=1.0):
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("MAX_LENGTH must be positive and finite")
    v = np.asarray(value, dtype=float)
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError("command(t) must return two finite numbers")
    return v / max(1, np.linalg.norm(v) / limit)


def script_vector(script, t):
    return normalize(script["command"](t), script.get("MAX_LENGTH", 1.0))


def screen_vector(dx, up, azimuth):
    # Screen right and screen up projected onto the horizontal plane.
    c, s = np.cos(azimuth), np.sin(azimuth)
    return normalize((-dx * s - up * c, dx * c - up * s))


class Take:
    def __init__(self):
        self.rows = []

    def add(self, state, command, camera, flags):
        self.rows.append(np.r_[state, command, camera, flags])

    def save(self, world, args):
        folder = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        np.savez_compressed(
            folder / "frames.npz", frames=np.array(self.rows), dt=world.dt
        )
        mj.mj_saveModel(world.model, str(folder / "world.mjb"))
        world.robot.save(folder)
        (folder / "settings.json").write_text(
            json.dumps(vars(args), default=str, indent=2), encoding="utf8"
        )
        if args.script:
            shutil.copyfile(args.script, folder / "scenario.py")
        print("Take:", folder, flush=True)
        return folder


def export(folder, size, camera="recorded", hide=(), name="film", camera_fn=None):
    data = np.load(folder / "frames.npz")
    dt = float(data["dt"])
    frames = data["frames"]
    model = mj.MjModel.from_binary_path(str(folder / "world.mjb"))
    scene = Scene(model, size, Robot.replay(folder, model))
    w, h = size
    out = folder / (name + ".mp4")
    if out.exists():
        out = folder / (name + datetime.now().strftime("_%H%M%S_%f.mp4"))
    tmp = out.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(1 / dt),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "8",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i, row in enumerate(frames):
            state, command, view, flags = (
                row[:-8],
                row[-8:-6],
                row[-6:-3],
                row[-3:].copy(),
            )
            if camera != "recorded":
                view = CAMERAS[camera]
            if camera_fn is not None:
                view = camera_fn(i * dt)
            for k in hide:
                flags[k] = 0
            image = scene.frame(state, command, view, i, flags)
            pipe.stdin.write(image.tobytes())
            if state[-1]:
                scene.reset()
            if i % 100 == 0:
                print(f"Encoding {i}/{len(frames)}", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("FFmpeg failed. The saved take is still available.")
    tmp.replace(out)
    print("Video:", out, flush=True)
    return out
