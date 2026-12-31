"""Display the latest spring-paw rollout in a process independent of PPO."""

import argparse
from collections import deque
import io
import time
from pathlib import Path

import mujoco
import numpy as np
import psutil
import viser

from .live_viewer import _body_scene
from .paw_attention import AttentionPanel
from .paw_metrics import MetricsPanel
from .paw_rewards import RewardPanel


# Observations pair left/right by joint. Actions group motors by side.
_MOTORS = (("Hip L", 0), ("Hip R", 3), ("Knee L", 1), ("Knee R", 4), ("Roll L", 2), ("Roll R", 5))


def task_name(frame, index):
    if frame["age"][index] == 0:
        return "Reset"
    return "Walk" if frame["command"][index, 0] > 0 else "Stand"


class WorldSelection:
    """Keep the chosen world across episode boundaries and viewer restarts."""

    def __init__(self, gui, env_ids, directory):
        self.path = directory / "selected_world.txt"
        self.options = {f"{i}: env {world}": int(world) for i, world in enumerate(env_ids)}
        labels = {world: label for label, world in self.options.items()}
        try:
            saved = int(self.path.read_text())
        except (OSError, ValueError):
            saved = None
        self.dropdown = gui.add_dropdown(
            "Training world", options=tuple(self.options), initial_value=labels.get(saved),
            hint="Sampled worlds. Selection is shared by connected viewers.",
        )
        self.tasks = {}
        self.last = None
        gui.add_button_group("Switch", ("Prev", "Next", "Walk", "Stand"),
                             hint="Walk and Stand select the next matching world once.").on_click(self._switch)
        self.note = gui.add_markdown("")

    async def _switch(self, event):
        # Viser dispatches async handlers serially on its event loop.
        choice = event.target.value
        labels = self.dropdown.options
        start = labels.index(self.dropdown.value)
        step = -1 if choice == "Prev" else 1
        tasks = self.tasks
        for offset in range(1, len(labels)):
            label = labels[(start + step * offset) % len(labels)]
            if choice in ("Prev", "Next") or tasks.get(self.options[label]) == choice:
                self.dropdown.value = label
                return
        if event.client is not None:
            event.client.add_notification(
                title="Selection unchanged",
                body=f"No other {choice} robot in this sample." if choice in ("Walk", "Stand")
                else "Only one robot in this sample.",
                auto_close_seconds=3.,
            )

    def resolve(self, frame):
        ids = frame["env_ids"].tolist()
        self.tasks = {world: task_name(frame, i) for i, world in enumerate(ids)}
        world = self.options[self.dropdown.value]
        if world != self.last:
            try:
                self.path.write_text(str(world))
            except OSError:
                pass  # The viewer can still switch worlds in a read-only replay.
            self.last = world
        return ids.index(world)

    def describe(self, frame, index):
        world = int(frame["env_ids"][index])
        tasks = tuple(self.tasks.values())
        self.note.content = (
            f"**env {world} · {self.tasks[world]}** · episode {frame['episode'][index]}  \n"
            f"{len(tasks)} sampled · {tasks.count('Walk')} Walk · {tasks.count('Stand')} Stand"
        )


def ppo_reward(frame, index):
    parts = dict(zip(frame["reward_names"], frame["terms"][index], strict=True))
    overspeed = f" · overspeed {parts['Overspeed']:+.6f}" if "Overspeed" in parts else ""
    return (
        f"**PPO reward {frame['reward'][index]:+.5f}** this step · "
        f"episode {frame['score'][index]:+.3f}  \n"
        f"Action Δ² {parts['Oscillation']:+.6f} · body rocking {parts['Body rocking']:+.6f}{overspeed}"
    )


def reward_table(frame, index):
    rows = ["| Reward | Step | Episode |", "|---|---:|---:|"]
    for label, amount, total in zip(frame["reward_names"], frame["terms"][index],
                                    frame["totals"][index], strict=True):
        rows.append(f"| {label} | {amount:+.5f} | {total:+.3f} |")
    rows.append(f"| **Total** | **{frame['reward'][index]:+.5f}** | **{frame['score'][index]:+.3f}** |")
    return "\n".join(rows)


def planar_orientation(direction):
    """Rotate a local +X line or arrow into its commanded world direction."""
    dx, dy = direction
    half = .5 * np.arctan2(float(dy), float(dx))
    return (np.cos(half), 0., 0., np.sin(half))


def world_target(frame, i):
    x, y, z = frame["command"][i]
    if "guide" in frame and task_name(frame, i) == "Walk":
        x, y = x * frame["guide"][i]
    return x, y, z


def walk_course(frame, i):
    # Velocity is in the body's horizontal frame. Project it onto the route,
    # independently of where the return arrow points on this step.
    qpos = frame["qpos"][i]
    w, x, y, z = qpos[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    forward, lateral = frame["velocity"][i]
    if "route" in frame:
        dx, dy = frame["route"][i]
        bearing = np.arctan2(dy, dx)
        error = yaw - bearing
        speed = np.cos(error) * forward - np.sin(error) * lateral
        error = np.degrees(np.arctan2(np.sin(error), np.cos(error)))
        parts = dict(zip(frame["reward_names"], frame["terms"][i], strict=True))
        tracking = ""
        if "tracked_speed" in frame and "Overspeed" in parts:
            tracking = (
                f"Filtered speed {frame['tracked_speed'][i]:+.3f} m/s  \n"
                f"Overspeed {parts['Overspeed']:+.6f} · body rocking {parts['Body rocking']:+.6f} per step  \n"
            )
        return (
            f"Along course **{speed:+.3f} m/s** · target {frame['command'][i, 0]:.3f} m/s  \n"
            f"{tracking}"
            f"Course {np.degrees(bearing):+.1f}° · heading error {error:+.1f}°  \n"
            f"**Offset {frame['cross_track'][i] * 100:+.1f} cm** · "
            f"filtered {frame['mean_cross_track'][i] * 100:+.1f} cm  \n"
            f"Cross-track {parts['Cross-track']:+.5f} · line drift {parts['Line drift']:+.5f} per step  \n"
            "Gold course · green command · blue trail\n\n"
        )
    # Recordings before randomized courses always target world +X.
    speed = np.cos(yaw) * forward - np.sin(yaw) * lateral
    return (
        f"Along +X **{speed:+.3f} m/s** · target {frame['command'][i, 0]:.3f} m/s  \n"
        f"Heading {np.degrees(yaw):+.1f}° · cross-track Y {qpos[1] * 100:+.1f} cm  \n"
        "Gold course · blue trail\n\n"
    )


def control_weights(frame, i):
    scales = f"Reference weight {frame['assist'][i]:.2%}"
    if "correction" in frame:
        scales += f" · policy scale {frame['correction'][i]:.2%}"
    if "minimal" in frame and task_name(frame, i) == "Walk":
        group = "Minimal" if frame["minimal"][i] else "Regular"
        scales = f"**{group} assistance group**  \n{scales}"
    return scales


def residual_table(frame, i):
    if task_name(frame, i) == "Reset":
        return "Waiting for first command"
    rows = [ppo_reward(frame, i) + "\n", control_weights(frame, i) + "\n"]
    if "knee_trim" in frame:
        rows.append(f"Gyro knee trim {frame['knee_trim'][i]:+.3f} · included in gait\n")
    columns = ["Motor", "Gait", "Policy", "Corr.", "Sent", "Δ²"]
    show_teacher = "teacher" in frame and task_name(frame, i) == "Walk"
    if show_teacher:
        columns.insert(2, "Teacher")
        rows.append("Teacher is the normalized imitation target. Gait is the weighted reference.\n")
    rows.append("Corr. is the policy contribution after scaling and clipping. "
                "Δ² is the second difference of the combined command.\n")
    rows.extend(["| " + " | ".join(columns) + " |", "|---|" + "---:|" * (len(columns) - 1)])
    gait = frame["reference"][i] * frame["assist"][i]
    for (name, j), sent in zip(_MOTORS, frame["actor"][i, 8:24:3], strict=True):
        teacher = f" {frame['teacher'][i, j]:+.2f} |" if show_teacher else ""
        rows.append(f"| {name} | {gait[j]:+.2f} |{teacher} "
                    f"{frame['policy'][i, j]:+.2f} | {sent - gait[j]:+.3f} | {sent:+.2f} | "
                    f"{frame['oscillation'][i, j]:+.3f} |")
    return "\n".join(rows)


def movement(frame, i):
    task = task_name(frame, i)
    course = ""
    gait = ""
    if task == "Walk" and "gait_hz" in frame:
        course = walk_course(frame, i)
        gait = (f"Gait **{frame['gait_hz'][i]:.2f} Hz** · stride ×{frame['stride_scale'][i]:.2f} "
                f"· roll ×{frame['roll_scale'][i]:.2f}\n\n")
        if "steer" in frame:
            steer = frame["steer"][i]
            gait += f"Stride correction L {-steer:+.1%} · R {steer:+.1%}\n\n"
    vx, vy = frame["velocity"][i]
    left, right = frame["contacts"][i].reshape(2, 3).any(1)
    support = ("Both" if right else "Left") if left else ("Right" if right else "Air")
    code, duration, score = frame["last_end"][i]
    last = frame["end_reasons"][int(code)]
    end = f"Last reset · {last} after {duration:.2f} s · {score:+.2f}" if code else "No resets yet"
    roll, pitch, yaw = np.degrees(frame["angular"][i])
    return (
        f"**{task}** · {end}\n\n"
        f"{course}{gait}"
        f"Body forward {vx:+.3f} · lateral {vy:+.3f} m/s\n\n"
        f"Support **{support}** · {frame['step_count'][i]} alternating steps  \n"
        f"{control_weights(frame, i)}\n\n"
        f"Roll {roll:+.1f} · pitch {pitch:+.1f} · yaw {yaw:+.1f} °/s"
    )


class PawViewer:
    def __init__(self, server, model, env_ids, directory):
        self.server = server
        self.model = model
        self.data = mujoco.MjData(model)
        self.toe_indices = [
            model.joint(f"{side}_toe_{toe}_joint").qposadr[0]
            for side in ("left", "right")
            for toe in ("front", "inner", "outer")
        ]
        server.gui.configure_theme(dark_mode=True, show_share_button=False, show_logo=False, control_width="large")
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
        self.selection = WorldSelection(server.gui, env_ids, directory)
        self.label = server.scene.add_label(
            "/live/world", "", anchor="bottom-center", font_screen_scale=.85,
        )
        self.trail = server.scene.add_line_segments(
            "/live/path", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(88, 212, 241), line_width=2,
        )
        starts = np.arange(0., 30., .15, dtype=np.float32)
        dashes = np.zeros((len(starts), 2, 3), dtype=np.float32)
        dashes[:, 0, 0] = starts
        dashes[:, 1, 0] = starts + .10
        dashes[:, :, 2] = .001
        self.course = server.scene.add_line_segments(
            "/live/course", points=dashes, colors=(255, 188, 80), line_width=2, visible=False,
        )
        self.arrow = server.scene.add_line_segments(
            "/live/guide",
            points=np.array([[[0., 0., 0.], [.29, 0., 0.]],
                             [[.29, 0., 0.], [.23, .035, 0.]],
                             [[.29, 0., 0.], [.23, -.035, 0.]]], dtype=np.float32),
            colors=(76, 238, 139), line_width=4, visible=False,
        )
        self.trails = {int(world): deque(maxlen=256) for world in env_ids}
        self.episodes = {}
        self.stamp = self.selected = None
        self.track = server.gui.add_checkbox("Track robot", initial_value=True)
        self.target = np.array([0., 0., .15])
        server.on_client_connect(self.focus)
        server.gui.add_button("Focus selected").on_click(lambda event: self.focus(event.client))
        self.status = server.gui.add_markdown("Waiting for rollout")
        self.episode = server.gui.add_markdown("")
        self.motion = server.gui.add_markdown("")
        with server.gui.add_folder("PPO rewards · selected robot", expand_by_default=True):
            self.rewards = RewardPanel(server.gui)
            with server.gui.add_folder("All reward components", expand_by_default=False):
                self.breakdown = server.gui.add_markdown("")
        self.metrics = MetricsPanel(server, directory)
        with server.gui.add_folder("Passive toes • simulation only", expand_by_default=False):
            self.toes = server.gui.add_markdown("")
            self.pads = server.gui.add_markdown("")
        with server.gui.add_folder("Body IMU and radar", expand_by_default=False):
            self.sensors = server.gui.add_markdown("")
            self.velocity = server.gui.add_markdown("")
        with server.gui.add_folder("Six motors", expand_by_default=False):
            self.motors = server.gui.add_markdown("")
            self.torque = server.gui.add_markdown("")
        with server.gui.add_folder("Residual PPO · gait and oscillation", expand_by_default=False):
            self.residual = server.gui.add_markdown("")
        self.attention = AttentionPanel(server)
        self.request = directory / "attention.txt"
        self.requested = None

    def request_attention(self, env_id):
        probe = self.attention
        wanted = env_id if probe.enabled.value and not probe.freeze.value else -1
        if wanted == self.requested:
            return
        try:
            tmp = self.request.with_suffix(".tmp")
            tmp.write_text(str(wanted))
            tmp.replace(self.request)
            self.requested = wanted
        except OSError:
            pass

    def focus(self, client):
        with client.atomic():
            client.camera.fov = np.deg2rad(40.)
            client.camera.position = self.target + np.array([.78, -.86, .57])
            client.camera.look_at = self.target

    def update_selection(self, frame, stamp):
        # Keep the selector active even while PPO is optimizing a frozen rollout.
        index = self.selection.resolve(frame)
        world = int(frame["env_ids"][index])
        if world != self.selected and self.attention.freeze.value:
            self.attention.freeze.value = False
        self.request_attention(world)
        if stamp == self.stamp and world == self.selected:
            return
        self.selection.describe(frame, index)
        if stamp != self.stamp:
            for i, env in enumerate(frame["env_ids"]):
                trail = self.trails[env]
                if self.episodes.get(env) != frame["episode"][i]:
                    trail.clear()
                    self.episodes[env] = frame["episode"][i]
                point = frame["qpos"][i, :2]
                if not trail or np.linalg.norm(point - trail[-1]) >= .005:
                    trail.append(point.copy())
        self.draw(frame, index)
        self.stamp, self.selected = stamp, world

    def update_course(self, frame, index):
        walking = task_name(frame, index) == "Walk" and "gait_hz" in frame
        self.course.visible = walking
        self.arrow.visible = walking and "guide" in frame
        if walking:
            route = frame["route"][index] if "route" in frame else (1., 0.)
            self.course.wxyz = planar_orientation(route)
        if self.arrow.visible:
            self.arrow.wxyz = planar_orientation(frame["guide"][index])
            self.arrow.position = self.target + np.array([0., 0., self.guide_height])

    def draw(self, frame, index):
        d = self.data
        d.qpos[:] = frame["qpos"][index]
        mujoco.mj_forward(self.model, d)
        self.target = d.body("base").xpos.copy()
        world = int(frame["env_ids"][index])
        task = task_name(frame, index)
        self.label.text = f"env {world} · {task}"
        # The base origin is below the centre of its box. Clear the highest
        # rotated corner even when the command points away from the camera.
        box = self.model.geom("base_collision")
        top = d.geom_xpos[box.id, 2] + np.abs(d.geom_xmat[box.id, 6:9]) @ box.size
        self.guide_height = top - self.target[2] + .045
        self.update_course(frame, index)
        self.label.position = self.target + np.array([0., 0., self.guide_height + .09])
        trail = self.trails[world]
        points = np.full((max(2, len(trail)), 3), .002, dtype=np.float32)
        points[:, :2] = np.asarray(trail) if trail else self.target[:2]
        self.trail.points = np.stack((points[:-1], points[1:]), axis=1)
        self.target[2] *= .75
        self.scene.update_from_arrays(d.xpos[None], d.xmat.reshape(1, -1, 3, 3))
        if self.track.value:
            for client in self.server.get_clients().values():
                camera = client.camera
                camera.position = self.target + (camera.position - camera.look_at)
                camera.look_at = self.target
        roll, pitch = np.rad2deg(frame["roll_pitch"][index])
        x, y, z = world_target(frame, index)
        self.episode.content = (
            f"**{frame['age'][index]:.2f} s** · XY ({self.target[0]:+.3f}, {self.target[1]:+.3f}) m  \n"
            f"**PPO reward {frame['reward'][index]:+.5f}** · episode {frame['score'][index]:+.3f}\n\n"
            f"Body {d.body('base').xpos[2]*1000:.0f} mm · roll {roll:+.1f}° · pitch {pitch:+.1f}°\n\n"
            f"{'World target' if 'gait_hz' in frame else 'Command'} XYZ ({x:+.2f}, {y:+.2f}, {z:+.2f})"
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
            f"Radar ({obs[24]:+.2f}, {obs[25]:+.2f}) m/s · {obs[26]:.0%} confidence\n\n"
            f"Next actor input · body XY ({obs[27]:+.3f}, {obs[28]:+.3f}) m/s · Z {obs[29]:.3f} m"
        )
        rows = [
            "Normalized commands (−1 to +1). Prev is the previous action in the actor input. "
            "MIT is the command applied after delay, before conversion to a target angle.\n",
            "| Motor | ° | rad/s | Prev | MIT |",
            "|---|---:|---:|---:|---:|",
        ]
        for (name, j), (q, dq, prev) in zip(_MOTORS, obs[6:24].reshape(6, 3), strict=True):
            action = frame["action"][index, j]
            rows.append(f"| {name} | {np.rad2deg(q):+.1f} | {dq:+.2f} | {prev:+.2f} | {action:+.2f} |")
        self.motors.content = "\n".join(rows)
        self.attention.update(frame, int(frame["env_ids"][index]))
        if "reward_names" not in frame:
            return
        self.motion.content = movement(frame, index)
        self.rewards.update(frame, index)
        self.breakdown.content = reward_table(frame, index)
        gaps = frame["clearance"][index] * 1000
        slip = frame["pad_speeds"][index]
        self.pads.content = (
            "Lowest edge in mm · slip in m/s\n\n| Pad | Left | Right |\n|---|---:|---:|\n"
            + "\n".join(f"| {name} | {gaps[j]:+.1f} / {slip[j]:.3f} | "
                         f"{gaps[j+3]:+.1f} / {slip[j+3]:.3f} |"
                         for j, name in enumerate(("Front", "Inner", "Outer"))))
        pair = frame["velocity_pair"][index].reshape(2, 3)
        self.velocity.content = (
            "Body velocity at the policy input · m/s\n\n| | X | Y | Z |\n|---|---:|---:|---:|\n"
            + "\n".join(f"| {name} | {a:+.3f} | {b:+.3f} | {c:+.3f} |"
                         for name, (a, b, c) in zip(("Predicted", "True"), pair, strict=True))
            if frame["age"][index] > 0 else "Waiting for first command")
        torque = ["Final physics substep · torque in N·m\n",
                  "| Motor | Goal ° | Request | Limit | Actual |", "|---|---:|---:|---:|---:|"]
        for name, j in _MOTORS:
            torque.append(f"| {name} | {np.degrees(frame['target'][index,j]):+.1f} | "
                          f"{frame['requested'][index,j]:+.2f} | {frame['capacity'][index,j]:.2f} | "
                          f"{frame['delivered'][index,j]:+.2f} |")
        self.torque.content = "\n".join(torque)
        self.residual.content = residual_table(frame, index)

    def update_status(self, frame, age):
        self.metrics.update(frame)
        phase = frame["phase"].item()
        state = "PPO update" if phase == "optimizer" else "Rollout"
        self.status.content = (
            f"**Spring paws · {frame['stage'].item()} curriculum**  \n"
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
        timestamp = None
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
                        viewer = PawViewer(server, model, frame["env_ids"], directory)
            except (FileNotFoundError, PermissionError):
                continue
            now = time.monotonic()
            with server.atomic():
                viewer.update_selection(frame, stamp)
                timestamp = stamp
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
