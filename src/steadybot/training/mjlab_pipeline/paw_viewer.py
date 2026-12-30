"""Display the latest spring-paw rollout in a process independent of PPO."""

import argparse
import io
import time
from pathlib import Path

import mujoco
import numpy as np
import psutil
import viser

from .live_viewer import _body_scene


class PawViewer:
    def __init__(self, server, model, env_ids):
        self.server = server
        self.model = model
        self.data = mujoco.MjData(model)
        self.toe_indices = [
            model.joint(f"{side}_toe_{toe}_joint").qposadr[0]
            for side in ("left", "right")
            for toe in ("front", "inner", "outer")
        ]
        server.gui.configure_theme(dark_mode=True, show_share_button=False, show_logo=False)
        self.scene = _body_scene(server, model, 1)
        self.scene.camera_tracking_enabled = False
        self.scene.show_only_selected = False
        server.scene.add_grid(
            "/studio/floor", width=60, height=60, cell_size=.1, section_size=.5,
            cell_color=(67, 77, 87), section_color=(101, 115, 126),
            plane_color=(41, 48, 57), plane_opacity=1., position=(0, 0, .0001), shadow_opacity=.3,
        )
        server.scene.add_light_hemisphere(
            "/studio/fill", sky_color=(205, 222, 247), ground_color=(104, 98, 90), intensity=.65
        )
        self.status = server.gui.add_markdown("Waiting for rollout")
        options = tuple(f"{i}: env {world}" for i, world in enumerate(env_ids))
        self.world = server.gui.add_dropdown("Training world", options=options)
        self.track = server.gui.add_checkbox("Track robot", initial_value=True)
        self.target = np.array([0., 0., .15])
        server.on_client_connect(self.focus)
        server.gui.add_button("Focus selected").on_click(lambda event: self.focus(event.client))
        self.episode = server.gui.add_markdown("")
        with server.gui.add_folder("Passive toes • simulation only"):
            self.toes = server.gui.add_markdown("")
        with server.gui.add_folder("Body IMU and radar"):
            self.sensors = server.gui.add_markdown("")
        with server.gui.add_folder("Six motors"):
            self.motors = server.gui.add_markdown("")

    def focus(self, client):
        with client.atomic():
            client.camera.fov = np.deg2rad(40.)
            client.camera.position = self.target + np.array([.56, -.62, .29])
            client.camera.look_at = self.target

    def draw(self, frame, index):
        d = self.data
        d.qpos[:] = frame["qpos"][index]
        mujoco.mj_forward(self.model, d)
        self.target = d.body("base").xpos.copy()
        self.target[2] *= .75
        self.scene.update_from_arrays(d.xpos[None], d.xmat.reshape(1, -1, 3, 3))
        if self.track.value:
            for client in self.server.get_clients().values():
                camera = client.camera
                camera.position = self.target + (camera.position - camera.look_at)
                camera.look_at = self.target
        roll, pitch = np.rad2deg(frame["roll_pitch"][index])
        x, y, z = frame["command"][index]
        self.episode.content = (
            f"**Episode {frame['age'][index]:.2f} s** · score {frame['score'][index]:+.2f} "
            f"· step {frame['reward'][index]:+.4f}\n\n"
            f"Body {d.body('base').xpos[2]*1000:.0f} mm · roll {roll:+.1f}° · pitch {pitch:+.1f}°\n\n"
            f"Command XYZ ({x:+.2f}, {y:+.2f}, {z:+.2f})"
        )
        angles = np.rad2deg(d.qpos[self.toe_indices])
        contacts = frame["contacts"][index].reshape(6)
        digits = [f"{a:+.1f}° {'●' if c else '○'}" for a, c in zip(angles, contacts, strict=True)]
        self.toes.content = (
            f"**{contacts.sum()}/6 pads down** · ● contact · ○ free\n\n"
            "| Toe | Left | Right |\n|---|---:|---:|\n" +
            "\n".join(f"| {name} | {digits[i]} | {digits[i+3]} |"
                      for i, name in enumerate(("Front", "Inner", "Outer")))
        )
        obs = frame["actor"][index]
        self.sensors.content = (
            "| Sensor | X | Y | Z |\n|---|---:|---:|---:|\n"
            f"| m/s² | {obs[0]:+.2f} | {obs[1]:+.2f} | {obs[2]:+.2f} |\n"
            f"| rad/s | {obs[3]:+.2f} | {obs[4]:+.2f} | {obs[5]:+.2f} |\n\n"
            f"Radar ({obs[24]:+.2f}, {obs[25]:+.2f}) m/s · {obs[26]:.0%} confidence"
        )
        # Actor observations pair left/right by joint. Actions group motors by side.
        rows = [
            "Normalized commands (−1 to +1). Prev is the previous action in the actor input. "
            "MIT is the command applied after delay, before conversion to a target angle.\n",
            "| Motor | ° | rad/s | Prev | MIT |",
            "|---|---:|---:|---:|---:|",
        ]
        actions = frame["action"][index].reshape(2, 3).T.flatten()
        names = ("Hip L", "Hip R", "Knee L", "Knee R", "Roll L", "Roll R")
        for name, (q, dq, prev), action in zip(names, obs[6:24].reshape(6, 3), actions, strict=True):
            rows.append(f"| {name} | {np.rad2deg(q):+.1f} | {dq:+.2f} | {prev:+.2f} | {action:+.2f} |")
        self.motors.content = "\n".join(rows)

    def update_status(self, frame, age):
        phase = frame["phase"].item()
        state = "PPO update" if phase == "optimizer" else "Rollout"
        self.status.content = (
            f"### Spring paws · {frame['stage'].item()}\n"
            f"**{state} · iteration {int(frame['iteration']):,}** · frame {age:.1f} s ago\n\n"
            f"{int(frame['num_envs']):,} robots · {int(frame['total_steps']):,} steps "
            f"· {float(frame['fps']):,.0f} steps/s"
        )


def run(directory: Path, port: int, parent: int):
    try:
        trainer = psutil.Process(parent)
    except psutil.NoSuchProcess:
        return
    model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    path = directory / "frame.npz"
    server = viser.ViserServer(host="127.0.0.1", port=port, label="STEADYBOT LIVE TRAINING")
    try:
        if server.get_port() != port:
            raise RuntimeError(f"Port {port} is busy")
        viewer = None
        timestamp = selected = None
        status_at = 0.
        while trainer.is_running():
            time.sleep(.04)
            try:
                stamp = path.stat().st_mtime_ns
                if stamp != timestamp:
                    # Release the file immediately so Windows can replace it during parsing.
                    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as archive:
                        frame = dict(archive)
                    if viewer is None:
                        viewer = PawViewer(server, model, frame["env_ids"])
            except (FileNotFoundError, PermissionError):
                continue
            index = int(viewer.world.value.split(":")[0])
            now = time.monotonic()
            with server.atomic():
                if stamp != timestamp or index != selected:
                    viewer.draw(frame, index)
                    timestamp, selected = stamp, index
                if now >= status_at:
                    viewer.update_status(frame, max(0., time.time() - stamp / 1e9))
                    status_at = now + .5
    finally:
        server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--parent", type=int, required=True)
    args = parser.parse_args()
    run(args.directory, args.port, args.parent)
