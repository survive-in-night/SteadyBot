"""CPU-only consumers for SteadyBot live training snapshots."""

from __future__ import annotations

from collections import deque
from bisect import bisect_right
import html
import json
import math
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Any

import mujoco
import numpy as np

_HEADER_SIZE = 64
_HEADER = struct.Struct("<8sQQdQ")
_MAGIC = b"STBTLIVE"


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _reach_label(frame):
    if "stand_warmup" in frame and frame["stand_warmup"][0]:
        return "Stand · flat"
    if "flat_reach" in frame and frame["flat_reach"][0]:
        return "ReachPoint · flat"
    if "reach_terrain" in frame:
        return "ReachPoint · mountains"
    if "reach_flat" in frame:
        return "ReachPoint · flat"
    return ""


def _tilt_status(frame, i):
    if "tilt_guard" not in frame:
        return ""
    if "done" in frame and frame["done"][i]:
        return "<p>Episode reset · awaiting first step</p>"
    cosine, fraction, blocked, recovery = frame["tilt_guard"][i]
    tilt = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    step = frame["instant_reward"][i]
    episode = frame["episode_reward"][i]
    state = " · bonuses blocked" if blocked else ""
    return (f"<p><b>Step reward {step:+.5f}</b><br>Episode total {episode:+.3f}<br>"
            f"Tilt from horizontal {tilt:.1f}° | Tilt credit {fraction:.0%}{state}<br>"
            f"Step before recovery {step - recovery:+.5f} | Recovery {recovery:+.5f}</p>")


def _motion_recovery(frame, i):
    if "motion_recovery" not in frame or "mit_diag" not in frame:
        return ""
    rate, reward, correction, left, right, limit, horizon = frame["motion_recovery"][i]
    sine = frame["pitch_guard"][i, 0]
    predicted = np.degrees(np.arcsin(np.clip(sine + horizon * (rate if sine * rate > 0 else 0), -1, 1)))
    angular = np.degrees(rate / np.sqrt(max(1 - sine**2, 1e-6)))
    lines = [
        f"Pitch rate {angular:+.1f}°/s | Risk at +{horizon:.2f} s {predicted:+.1f}°",
        f"Support L {int(left)} R {int(right)} | Corrective torque {'yes' if correction else 'no'}",
        f"Recovery/step {reward:+.5f} | Wheel limit {limit:g} " + ("Nm" if "wheel_torque" in frame else "rad/s"),
    ]
    for side, index in (("L", 2), ("R", 6)):
        if "wheel_torque" in frame:
            lines.append(f"{side} requested {frame['mit_diag'][i, index, 2]:+.2f} / delivered {frame['mit_delivered'][i, index]:+.2f} Nm")
            continue
        goal, actual, _, saturated = frame["mit_diag"][i, index]
        lines.append(f"{side} cmd {goal:+.2f} ({abs(goal)/limit:.0%}) | actual {actual:+.2f} rad/s"
                     + (" · torque limited" if saturated else ""))
    return "<p>" + "<br>".join(lines) + "</p>"


def _reach_conditions(frame, i):
    """Use the trainer's hold clock, including when snapshots skip control steps."""
    mixed_reach = "jump_mix" in frame and int(frame["jump_data"][i, 18]) == 7
    if not (_reach_label(frame) or mixed_reach) or "exercise_data" not in frame:
        return ""
    if frame["done"][i] or not frame["episode_step"][i]:
        return "<p>ReachPoint · new episode</p>"
    j = frame["jump_data"][i]
    left, _, speed, bearing, _, hold, _ = frame["exercise_data"][i]
    distance, radius = frame["goal_error"][i], frame["hold_radius"][i]
    speed_limit, yaw_limit = frame.get("reach_limits", (.10, .25))
    speed_ok = speed <= np.float32(speed_limit)
    support = bool(j[44] and j[45])
    upright = j[43] > np.float32(.94)
    vertical = abs(j[7]) < np.float32(.18)
    # Older snapshots contain the exact combined quiet flag but only smoothed
    # yaw. Do not present the smoothed value as an instantaneous measurement.
    yaw_ok = bool(j[39]) if speed_ok else None
    yaw_text, settle_s, stable = "", .3, None
    if "reach_support" in frame:
        yaw, stable, settle_s = frame["reach_support"][i]
        yaw_ok = abs(yaw) <= np.float32(yaw_limit)
        yaw_text = f"{abs(yaw):.3f} / "
    checks = [
        ("Distance", f"{distance:.3f} / {radius:.3f} m", distance <= radius),
        ("XY speed", f"{speed:.3f} / {speed_limit:.3f} m/s", speed_ok),
        ("Yaw rate", f"{yaw_text}≤ {yaw_limit:.3f} rad/s", yaw_ok),
        ("Support", f"L {int(j[44])} · R {int(j[45])}", support),
        ("Tilt from horizontal", f"{math.degrees(math.acos(np.clip(j[43], -1, 1))):.1f}° &lt; 19.95°", upright),
        ("Vertical speed", f"{abs(j[7]):.3f} &lt; 0.180 m/s", vertical),
    ]
    settled = stable >= settle_s - 1e-5 if stable is not None else (
        True if hold > 0 else False if not (support and upright and vertical)
        or (speed_ok and yaw_ok and distance <= radius) else None)
    duration = f"{min(stable, settle_s):.2f} / " if stable is not None else ""
    checks.append(("Stable support", f"{duration}{settle_s:.2f} s", settled))
    rows = []
    for label, value, ok in checks:
        status = "N/A" if ok is None else "OK" if ok else "WAIT"
        color = "#888" if ok is None else "#12965a" if ok else "#cc6400"
        rows.append(f'{label} {value} · <b style="color:{color}">{status}</b>')
    credit = ""
    if "reach_credit" in frame:
        bonus, cost = frame["reach_credit"][i]
        credit = f"<p>Hold bonus {bonus:+.4f} · Timer reset {-cost:+.4f} this step</p>"
    if "reach_grace" in frame:
        paused, gap, budget, reason = frame["reach_grace"][i]
        if budget:
            state = "Paused" if paused else "Holding" if hold else "Waiting"
            causes = ", ".join(label for k, (label, _, _) in enumerate(checks[:6])
                               if int(reason) & (1 << k))
            credit += (f"<p><b>{state}</b> · Grace used {gap:.2f} / {budget:.2f} s"
                       f"<br>Last interruption · {causes or 'none'}</p>")
    if "climb_torque" in frame:
        strength, added = frame["climb_torque"][i]
        credit += f"<p>Uphill residual {strength:.1%} · {added:+.3f} Nm per wheel</p>"
    if "wheel_guide" in frame:
        pl, pr, tl, tr, fl, fr, alpha, phase, solo, update, loss = frame["wheel_guide"][i]
        mode = ("Turn", "Drive", "Brake")[int(phase)]
        status = "Solo" if solo else "Assisted" if alpha else "Unaided"
        credit += (f"<p><b>Wheel residual · {status}</b> · {mode} · {alpha:.1%}<br>"
                   f"Policy L/R {pl:+.2f} / {pr:+.2f} rad/s<br>"
                   f"Reference L/R {tl:+.2f} / {tr:+.2f} rad/s<br>"
                   f"Final L/R {fl:+.2f} / {fr:+.2f} rad/s<br>"
                   f"Update {update:.0f} · Last weighted imitation loss {loss:.6f} (batch)</p>")
    if "wheel_boost" in frame:
        left, right = frame["wheel_boost"][i]
        credit += (f"<p><b>Wheel boost</b> · L/R {left:+.2f} / {right:+.2f} rad/s<br>"
                   f"Drive {(left+right)*.5:+.2f} · Steering {(right-left)*.5:+.2f} rad/s</p>")
    if "leg_guide" in frame:
        data = frame["leg_guide"][i]
        credit += "<p><b>Leg residual · L/R degrees</b><br>Policy → reference → final · weighted loss (batch)"
        for k, name in enumerate(("Hip", "Knee", "Hip Roll")):
            pairs = [f"{data[n+2*k]:+.1f}/{data[n+2*k+1]:+.1f}" for n in (3, 9, 15)]
            credit += (f"<br><b>{name} · {data[k]:.1%}</b> · {data[21+k]:.6f}<br>"
                       + " → ".join(pairs))
        credit += "</p>"
    if "orbit_feedback" in frame and radius < distance < 1.5:
        arc, closing, penalty = frame["orbit_feedback"][i]
        credit += (f"<p>Orbit speed {abs(arc):.3f} m/s · Closing {closing:+.3f} m/s"
                   f"<br>Orbit penalty/step {-penalty:+.5f}</p>")
    if "reach_braking" in frame and distance <= .7:
        limit, lateral, cost = frame["reach_braking"][i]
        cross = f" · Tangential speed {lateral:.3f} m/s" if distance > radius else ""
        credit += (f"<p>XY braking limit {limit:.3f} m/s{cross}"
                   f"<br>Extra braking penalty/step {-cost:+.5f}</p>")
    if "reach_turn" in frame:
        turn, away, weight, yaw = frame["reach_turn"][i]
        state = ("Braking zone" if distance <= .7 else "Turning away" if away > 0
                 else "Turning toward" if turn > 0 or weight < 1 else "Tracking")
        credit += (f"<p><b>{state}</b> · Yaw {yaw:+.2f} rad/s<br>"
                   f"Turn bonus {turn:+.4f} · Away {-away:+.4f} this step<br>"
                   f"No-progress penalty weight {weight:.0%}</p>")
    return (f"<h4>ReachPoint · Hold {hold:.2f} / 2.00 s</h4>"
            f'<progress value="{hold:.4f}" max="2" style="width:100%"></progress>'
            + credit + "<br>".join(rows)
            + f"<p>Remaining {left:.1f} s · Bearing {bearing:+.1f}°<br>"
              f"XYZ ({j[0]:+.3f}, {j[1]:+.3f}, {j[2]:.2f}) · Step {j[46]:+.4f}</p>")


def _hold_status(frame, selected):
    if "hold_speed" not in frame:
        return ""
    if frame["done"][selected] or frame["episode_step"][selected] == 0:
        return "<p>Hold: new episode</p>"
    checks = [
        ("Distance", "goal_error", "hold_radius", "m"),
        ("XY speed", "hold_speed", "hold_speed_limit", "m/s"),
        ("Yaw rate", "hold_yaw", "hold_yaw_limit", "rad/s"),
    ]
    rows = []
    for label, key, limit, unit in checks:
        value, maximum = frame[key][selected], frame[limit][selected]
        status = "OK" if value <= maximum else "<strong>OVER</strong>"
        rows.append(f"{label} {value:.3f} / {maximum:.3f} {unit} · {status}")
    return "<p>" + "<br>".join(rows) + "</p>"


class LiveSnapshotReader:
    def __init__(self, session_path: Path) -> None:
        self.session_path = session_path.resolve()
        self.session: dict[str, Any] = {}
        self._file = None
        self._mmap: mmap.mmap | None = None
        self.last_sequence = 0
        self._metadata_refresh = 0.0
        self._connect()

    def _load_session(self) -> dict[str, Any]:
        last_error: OSError | json.JSONDecodeError | None = None
        for _ in range(20):
            try:
                self.session = json.loads(
                    self.session_path.read_text(encoding="utf-8")
                )
                if self.session.get("status") in {"starting", "running", "evaluating"}:
                    training_pid = int(self.session.get("training_pid", -1))
                    if not _process_alive(training_pid):
                        self.session["status"] = "fault"
                        self.session["fault"] = (
                            f"training process {training_pid} exited without a final descriptor"
                        )
                return self.session
            except (OSError, json.JSONDecodeError) as exc:
                # Windows can briefly deny a read while the publisher replaces
                # the descriptor.  A dropped metadata refresh must never kill
                # the viewer or freeze an otherwise healthy live stream.
                last_error = exc
                time.sleep(0.01)
        if self.session:
            return self.session
        assert last_error is not None
        raise last_error

    def _connect(self) -> None:
        session = self._load_session()
        deadline = time.monotonic() + 30.0
        while True:
            buffer_value = session.get("buffer_path")
            buffer_path = Path(buffer_value) if buffer_value else None
            if buffer_path is not None and buffer_path.exists():
                self._file = buffer_path.open("rb")
                self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                return
            mapping_size = int(session.get("mapping_size", 0))
            mapping_name = session.get("mapping_name")
            if os.name == "nt" and mapping_name and mapping_size:
                self._mmap = mmap.mmap(
                    -1, mapping_size, tagname=mapping_name, access=mmap.ACCESS_READ
                )
                if self._mmap[: len(_MAGIC)] == _MAGIC:
                    return
                self._mmap.close()
                self._mmap = None
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"live Windows memory mapping did not appear: {mapping_name}"
                )
            time.sleep(0.1)
            session = self._load_session()

    def read(self) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
        assert self._mmap is not None
        if time.monotonic() >= self._metadata_refresh:
            self._load_session()
            self._metadata_refresh = time.monotonic() + 0.5
        session = self.session
        magic, slot, sequence, timestamp, dropped = _HEADER.unpack_from(self._mmap, 0)
        if magic != _MAGIC or sequence == 0 or sequence == self.last_sequence:
            return None, session
        slot_bytes = int(session["slot_bytes"])
        base = _HEADER_SIZE + int(slot) * slot_bytes
        arrays: dict[str, np.ndarray] = {}
        for name, spec in session["fields"].items():
            dtype = np.dtype(spec["dtype"])
            start = base + int(spec["offset"])
            count = int(np.prod(spec["shape"], dtype=np.int64))
            arrays[name] = np.frombuffer(
                self._mmap, dtype=dtype, count=count, offset=start
            ).reshape(spec["shape"]).copy()
        _, _, verify_sequence, _, verify_dropped = _HEADER.unpack_from(self._mmap, 0)
        if verify_sequence != sequence:
            return None, session
        arrays["snapshot_time"] = arrays.get("captured_at", np.asarray([timestamp], dtype=np.float64))
        arrays["dropped_frames"] = np.asarray([verify_dropped], dtype=np.int64)
        self.last_sequence = sequence
        return arrays, session

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
        if self._file is not None:
            self._file.close()


def _matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    from viser.transforms import SO3
    return SO3.from_matrix(matrix).wxyz


def _wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = quaternion / np.maximum(np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = np.moveaxis(q, -1, 0)
    result = np.empty(q.shape[:-1] + (3, 3), dtype=q.dtype)
    result[..., 0, 0] = 1 - 2 * (y * y + z * z)
    result[..., 0, 1] = 2 * (x * y - z * w)
    result[..., 0, 2] = 2 * (x * z + y * w)
    result[..., 1, 0] = 2 * (x * y + z * w)
    result[..., 1, 1] = 1 - 2 * (x * x + z * z)
    result[..., 1, 2] = 2 * (y * z - x * w)
    result[..., 2, 0] = 2 * (x * z - y * w)
    result[..., 2, 1] = 2 * (y * z + x * w)
    result[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return result


def _slerp_wxyz(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    dot = np.sum(left * right, axis=-1, keepdims=True)
    right = np.where(dot < 0.0, -right, right)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    sine = np.sin(angle)
    linear = sine < 1e-6
    a = np.where(linear, 1.0 - alpha, np.sin((1.0 - alpha) * angle) / np.maximum(sine, 1e-12))
    b = np.where(linear, alpha, np.sin(alpha * angle) / np.maximum(sine, 1e-12))
    result = a * left + b * right
    return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)


def interpolate_training_frame(
    previous: dict[str, np.ndarray], current: dict[str, np.ndarray], alpha: float
) -> dict[str, np.ndarray]:
    """Interpolate display transforms only; telemetry remains exact/current."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    result = dict(current)
    continuous = (
        (previous["episode"] == current["episode"])
        & ~current["done"].astype(bool)
        & ~current["terminal"].astype(bool)
    )
    mask3 = continuous[:, None, None]
    result["body_xpos"] = np.where(
        mask3,
        previous["body_xpos"] + alpha * (current["body_xpos"] - previous["body_xpos"]),
        current["body_xpos"],
    )
    if "wheel_xy" in current:
        for name in ("wheel_xy", "goal_xy"):
            result[name] = np.where(continuous[:, None], previous[name] + alpha * (current[name] - previous[name]), current[name])
        result["goal_error"] = np.linalg.norm(result["goal_xy"] - result["wheel_xy"], axis=1)
    left_q = _matrix_to_wxyz(previous["body_xmat"])
    right_q = _matrix_to_wxyz(current["body_xmat"])
    body_q = _slerp_wxyz(left_q, right_q, alpha)
    result["body_xmat"] = np.where(
        continuous[:, None, None, None], _wxyz_to_matrix(body_q), current["body_xmat"]
    )
    if current["mocap_pos"].shape[1]:
        result["mocap_pos"] = np.where(
            mask3,
            previous["mocap_pos"] + alpha * (current["mocap_pos"] - previous["mocap_pos"]),
            current["mocap_pos"],
        )
        result["mocap_quat"] = np.where(
            continuous[:, None, None],
            _slerp_wxyz(previous["mocap_quat"], current["mocap_quat"], alpha),
            current["mocap_quat"],
        )
    if "geom_world_pos" in current:
        result["geom_world_pos"] = np.where(mask3,
            previous["geom_world_pos"] + alpha*(current["geom_world_pos"]-previous["geom_world_pos"]),
            current["geom_world_pos"])
    if "geom_world_mat" in current:
        shape = current["geom_world_mat"].shape
        left = previous["geom_world_mat"].reshape(shape[0], -1, 3, 3)
        right = current["geom_world_mat"].reshape(left.shape)
        interp = _wxyz_to_matrix(_slerp_wxyz(_matrix_to_wxyz(left), _matrix_to_wxyz(right), alpha))
        result["geom_world_mat"] = np.where(continuous[:, None, None, None], interp, right).reshape(shape)
    return result


def replay_clip(frames, world: int, overview: bool):
    """Freeze a contiguous episode; slice costly transforms before interpolation."""
    segments = []
    current = []
    for frame in frames:
        episode = int(frame["episode"][world])
        step = int(frame["episode_step"][world])
        if current and (episode != current[-1][0] or step < current[-1][1]):
            segments.append(current)
            current = []
        if current and step == current[-1][1]:
            current.pop()
        current.append((episode, step, frame))
    # Prefer the last complete recording when the new episode has just reset.
    candidates = [segment for segment in segments if len(segment) > 1]
    chosen = candidates[-1] if candidates else current
    if len(current) > 1 and (not candidates or current[-1][1]-current[0][1] >= chosen[-1][1]-chosen[0][1]):
        chosen = current
    result = []
    for _, step, frame in chosen:
        count = len(frame["env_ids"])
        sample = frame if overview else {
            name: value[world:world+1] if value.shape[0] == count else value
            for name, value in frame.items()
        }
        result.append((step, sample))
    return result


def _visual_offsets(count: int, spacing: float = 2.5) -> np.ndarray:

    columns = min(4, max(1, count))
    rows = math.ceil(count / columns)
    offsets = np.zeros((count, 3), dtype=np.float32)
    for index in range(count):
        row, column = divmod(index, columns)
        offsets[index, :2] = ((column-(columns-1)/2)*spacing, ((rows-1)/2-row)*spacing)
    return offsets


def _is_task_geom(name: str) -> bool:
    short_name = name.rsplit("/", 1)[-1]
    return short_name.startswith(("dsl_", "rough_")) or short_name in {"obstacle","floor","platform","ramp"}


def _velocity_plot(history):
    values = np.asarray(history)
    result = ('<h4>Body velocity · before action · m/s</h4>'
              '<span style="color:#0088ad">Prediction</span> / '
              '<span style="color:#d96315">Simulation</span>')
    for axis, name in enumerate("XYZ"):
        pair = values[:, [axis, axis + 3]]
        scale = max(0.1, float(np.abs(pair).max()))
        result += (f'<p>V{name} {pair[-1,0]:+.3f} / {pair[-1,1]:+.3f} · ±{scale:.2f}</p>'
                   '<svg viewBox="0 0 300 76" style="background:#15191f;width:100%">'
                   '<path d="M0 38H300" stroke="#66717a"/>')
        for samples, color in zip(pair.T, ("#58d4ff", "#ff914c")):
            points = " ".join(f"{i*300/max(len(samples)-1,1):.1f},{38-35*x/scale:.1f}"
                              for i,x in enumerate(samples))
            result += f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2"/>'
        result += "</svg>"
    return result


def _sparkline(values: deque[float], width: int = 300, height: int = 90) -> str:
    if not values:
        return ""
    data = np.asarray(values, dtype=float)
    low = data.min()
    span = max(data.max()-low, 1e-9)
    points = " ".join(f"{i*width/max(1,len(data)-1):.1f},{height-(v-low)*height/span:.1f}" for i,v in enumerate(data))
    return f'<svg width="100%" viewBox="0 0 {width} {height}" style="background:#15171c;border-radius:6px"><polyline points="{points}" fill="none" stroke="#63d2ff" stroke-width="2"/></svg>'


def objective_columns(session, session_path):
    program = session
    if "ppo_objectives" not in session:
        snapshot = session_path.parent.parent / "scenario.json"
        program = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.exists() else {}
    objectives = program.get("ppo_objectives", {})
    terms = session.get("reward_terms", [])
    if "hardware" in session.get("fields",{}) and not objectives:
        groups={
            "Balance":("height","support","reach","wobble","level","height_error","height_progress","spin","drift","recovery"),
            "Motion":("travel","target"),
            "Jump":("preload","takeoff","apex","landing"),
            "Effort and falls":("effort","failure"),
        }
        return {name:[terms.index(t) for t in keys if t in terms] for name,keys in groups.items()}
    return {
        name: [terms.index(term) for term in objectives[name]]
        for name in dict.fromkeys(program.get("ppo_passes", objectives))
    }


def _body_scene(server, model, num_envs):
    from mjviser import ViserMujocoScene

    class BodyScene(ViserMujocoScene):
        @staticmethod
        def _geom_subgroup_fingerprint(mj_model, geom_ids, is_mocap):
            # Keep batched instances across worlds, but never merge left and
            # right links into one visibility toggle under the first body's name.
            signature = ViserMujocoScene._geom_subgroup_fingerprint(
                mj_model, geom_ids, is_mocap
            )
            return int(mj_model.geom_bodyid[geom_ids[0]]), signature

    return BodyScene(server, model, num_envs)


def fall_description(info):
    _, contact, clearance, height, cosine, age, *extra = info
    causes = []
    if extra and extra[0]:
        causes.append("leg contact with ground")
    if contact:
        causes.append("body contact")
    if clearance <= 0:
        causes.append("corner at ground")
    if height < .087:
        causes.append("low base")
    if cosine < .55:
        causes.append("tilt")
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return (f"{', '.join(causes)} after {age:.2f} s · tilt {angle:.1f}° · "
            f"base {height*1000:.0f} mm · clearance {clearance*1000:.1f} mm")


class ViserLiveViewer:
    def __init__(self, reader: LiveSnapshotReader, *, open_browser: bool) -> None:
        import viser

        self.reader = reader
        session = reader.session
        self.model = mujoco.MjModel.from_binary_path(session["model_path"])
        self.base_id = self.model.body("robot/base").id
        self.task_geom_ids = [
            geom_id for geom_id in range(self.model.ngeom)
            if (name := mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            )) is not None and _is_task_geom(name)
        ]
        for geom_id in self.task_geom_ids:
            self.model.geom_group[geom_id] = 5
        self.land = None
        if self.model.nhfield and "land_region" in session["fields"]:
            from .terrain_view import TerrainView
            self.land = TerrainView(self.model)
            # Render local terrain patches separately from the robot meshes.
            banks = [g for g in self.task_geom_ids if self.model.geom(g).name.endswith(
                ("dsl_near_floor", "dsl_far_floor", "dsl_step_floor"))]
            for geom in self.task_geom_ids:
                if geom in banks:
                    continue
                self.model.geom_type[geom] = mujoco.mjtGeom.mjGEOM_BOX
                self.model.geom_dataid[geom] = -1
                self.model.geom_size[geom] = .0001
            self.task_geom_ids = banks
        self.server = viser.ViserServer(
            port=int(os.getenv("STEADYBOT_LIVE_PORT", "0")) or 8080, label="STEADYBOT LIVE TRAINING"
        )
        self.scene = _body_scene(
            self.server, self.model, len(session["sample_env_ids"])
        )
        extent = 60 if self.land is None else 512
        self.server.scene.add_grid("/studio/floor", width=extent, height=extent, cell_size=.25,
            section_size=1., cell_color=(67,77,87), section_color=(101,115,126),
            plane_color=(41,48,57), plane_opacity=1., position=(0,0,.002 if self.land is None else -.95), shadow_opacity=.3)
        self.server.scene.add_light_hemisphere("/studio/fill", sky_color=(205,222,247), ground_color=(104,98,90), intensity=.65)
        self.scene.camera_tracking_enabled = False
        self.scene.show_only_selected = False
        options = tuple(
            f"{local}: env {world}" for local, world in enumerate(session["sample_env_ids"])
        )
        self.mode = self.server.gui.add_dropdown(
            "View", options=("Overview 4x4", "Selected world"), initial_value=os.getenv("STEADYBOT_LIVE_INITIAL_VIEW", "Selected world")
        )
        self.playback = self.server.gui.add_dropdown("Playback", options=("Live", "Replay 1×"), initial_value=os.getenv("STEADYBOT_LIVE_PLAYBACK", "Live"))
        self._clip_version = 0
        self.restart = self.server.gui.add_button("Replay latest episode fragment")
        self.restart.on_click(self._restart_replay)
        self.age = self.server.gui.add_markdown("Waiting for a snapshot")
        self.world = self.server.gui.add_dropdown(
            "Training world", options=options, initial_value=options[0]
        )
        with self.server.gui.add_folder("Camera"):
            self.track_camera = self.server.gui.add_checkbox(
                "Track selected", initial_value=True
            )
            self.show_pivot = self.server.gui.add_checkbox(
                "Show camera pivot", initial_value=False
            )
            self.angle = self.server.gui.add_dropdown("Camera angle", options=("Three-quarter", "Front"))
            self.contacts = self.server.gui.add_checkbox("Contact points", initial_value=False)
            self.focus_button = self.server.gui.add_button("Focus selected")
            self.fov = self.server.gui.add_slider(
                "FOV (°)", min=20, max=120, step=1, initial_value=60
            )
        self.camera_pivot = self.server.scene.add_frame(
            "/live/camera_pivot", show_axes=True, axes_length=0.12,
            axes_radius=0.004,
        )
        self.stats = self.server.gui.add_html("Waiting for the first training snapshot…")
        # A local iframe measures the tab animation cadence independently of Python.
        self.server.gui.add_html("""<iframe title="Tab frame timing" sandbox="allow-scripts"
            style="border:0;height:24px;width:100%" srcdoc="&lt;body style='margin:0;color:gray;font:14px sans-serif'&gt;Tab FPS …
            &lt;script&gt;let start=performance.now(), n=0;function tick(t){n++;
            if(t-start&gt;=1000){document.body.textContent='Tab FPS (rAF) '+Math.round(n*1000/(t-start));start=t;n=0;}
            requestAnimationFrame(tick);}requestAnimationFrame(tick);&lt;/script&gt;"></iframe>""")
        url = f"http://localhost:{self.server.get_port()}"
        viewer_status = reader.session_path.with_name("viewer.json")
        tmp = viewer_status.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "pid": os.getpid(),
                                   "training_pid": session.get("training_pid"),
                                   "log": str(reader.session_path.with_name("viewer.log"))}), encoding="utf-8")
        tmp.replace(viewer_status)
        if extra := os.getenv("STEADYBOT_LIVE_STATUS"):
            target = Path(extra)
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(viewer_status.read_bytes())
            temporary.replace(target)
        self.attention_head = None
        self._attention_sample = None
        self._attention_key = None
        self._next_attention = 0.0
        if "spatial" in session["fields"]:
            from .universal_view import HEADS, POOL_GROUPS
            options = HEADS if "local_heads" in session["fields"] else HEADS[:1]
            with self.server.gui.add_folder("Attention"):
                self.attention_head = self.server.gui.add_dropdown(
                    "Query head", options=options, initial_value=options[0]
                )
                if "pool_weights" in session["fields"]:
                    self.pool_group = self.server.gui.add_dropdown(
                        "Pooling source", options=POOL_GROUPS, initial_value=POOL_GROUPS[0]
                    )
                    self.pool_group.on_update(self._head_changed)
                self.freeze_attention = self.server.gui.add_checkbox(
                    "Freeze attention", initial_value=False
                )
                self.attention_html = self.server.gui.add_html("")
                self.freeze_attention.on_update(self._head_changed)
                self.attention_head.on_update(self._head_changed)
        self.score = self.server.gui.add_html("")
        self.show_labels = self.server.gui.add_checkbox("Robot labels", initial_value=True)
        self.labels = [self.server.scene.add_label(
            f"/live/label/{i}", f"env {world}", depth_test=False,
            anchor="bottom-center", font_screen_scale=.75,
        ) for i, world in enumerate(session["sample_env_ids"])]
        self.goals = [self.server.scene.add_icosphere(
            f"/live/goal/{i}", radius=.09, color=(255, 65, 30))
            for i in range(len(session["sample_env_ids"]))] if "goal_xy" in session["fields"] else []
        colors = [(75, 82, 92), (174, 64, 64), (42, 49, 57)]
        self.boxes: list[list[Any]] = []
        for local in range(len(session["sample_env_ids"])):
            row = []
            for geom_id in self.task_geom_ids:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                short_name = name.rsplit("/", 1)[-1]
                color = colors[2] if short_name.endswith("_floor") or short_name == "floor" else colors[0 if "rough" in short_name or "cells" in short_name else 1]
                row.append(self.server.scene.add_box(
                    f"/live/task/{local}/{geom_id}", color=color,
                    dimensions=(1.0, 1.0, 1.0), visible=False,
                ))
            self.boxes.append(row)
        self.goal_lines = {}
        self.trail_key = None
        self.trails = [deque(maxlen=32), deque(maxlen=32)]
        self.objective_columns = objective_columns(session, reader.session_path)
        snapshot = reader.session_path.parent.parent / "scenario.json"
        program = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.exists() else {}
        course = program.get("jump", {}).get("universal", {}).get("reach_course", {})
        self.front_only_updates = course.get("front_only_updates", 0)
        self.objective_history = {name: deque(maxlen=180) for name in self.objective_columns}
        self.velocity_history = deque(maxlen=180)
        self.history: deque[float] = deque(maxlen=180)
        self.last_episode = None
        self.snapshot_fps = 0.0
        self.display_fps = 0.0
        self._last_display_time = time.monotonic()
        self._dirty = False
        self._last_frame: dict[str, np.ndarray] | None = None
        self._display_frame: dict[str, np.ndarray] | None = None
        self._last_session: dict[str, Any] | None = None
        self.playback.on_update(self._view_changed)
        self.mode.on_update(self._view_changed)
        self.world.on_update(self._view_changed)
        self.camera_pivot.visible = False
        self.angle.on_update(lambda _: self._focus_clients(reset_position=True))
        self.focus_button.on_click(lambda _: self._focus_clients(reset_position=True))
        self.show_pivot.on_update(
            lambda _: setattr(self.camera_pivot, "visible", self.show_pivot.value)
        )
        self.fov.on_update(lambda _: self._set_fov())
        self.server.on_client_connect(self._client_connected)
        if open_browser:
            self._open_windows_browser(f"http://localhost:{self.server.get_port()}")

    def _camera_target(self) -> np.ndarray:
        if self._display_frame is None or self.mode.value == "Overview 4x4":
            return np.asarray([0.0, 0.0, 0.10], dtype=np.float64)
        frame = self._display_frame
        selected = 0 if len(frame["env_ids"]) == 1 else int(str(self.world.value).split(":", 1)[0])
        return (
            frame["body_xpos"][selected, self.base_id]
            - frame["env_origins"][selected]
        ).astype(np.float64)

    def _set_fov(self) -> None:
        for client in self.server.get_clients().values():
            client.camera.fov = math.radians(float(self.fov.value))

    def _focus_clients(self, *, reset_position: bool) -> None:
        target = self._camera_target()
        self.camera_pivot.position = target
        for client in self.server.get_clients().values():
            if reset_position:
                offset = (
                    np.asarray([6.5, -6.5, 4.5])
                    if self.mode.value == "Overview 4x4"
                    else np.asarray([0.9, -0.9, 0.55])
                )
                if self.angle.value == "Front" and self.mode.value == "Selected world" and self._display_frame is not None:
                    heading = self._display_frame["body_xmat"][0 if len(self._display_frame["env_ids"]) == 1 else self.world.options.index(self.world.value), self.base_id].reshape(3,3)[:,0]
                    offset = np.array([heading[0]*1.3,heading[1]*1.3,.14])
                client.camera.position = target + offset
            elif self.track_camera.value:
                # Browser camera reports can lag a respawn by several frames.
                # Take both ends of the viewing vector from the same camera.
                offset = client.camera.position - client.camera.look_at
                client.camera.position = target + offset
            if reset_position or self.track_camera.value:
                client.camera.look_at = target

    def _restart_replay(self, _):
        self._clip_version += 1
        self.playback.value = "Replay 1×"

    def _head_changed(self, _) -> None:
        # Redraw even when the trainer is busy with PPO or replay is paused.
        if self._display_frame is not None:
            frame = self._display_frame
            index = 0 if len(frame["env_ids"]) == 1 else self.world.options.index(self.world.value)
            self._show_attention(frame, index)

    def _show_attention(self, frame, selected):
        from .universal_view import attention_panel
        head = self.attention_head.options.index(self.attention_head.value)
        if self._attention_sample is None or not self.freeze_attention.value:
            # Keep just this robot's arrays. A frozen map can switch heads
            # while the rest of the viewer continues receiving live frames.
            self._attention_sample = {
                name: frame[name][selected:selected + 1].copy()
                for name in ("env_ids", "spatial", "local_heads", "temporal", "pool_weights", "pool_age")
                if name in frame
            }
        group = getattr(self, "pool_group", None)
        source = group.options.index(group.value) if group is not None else 0
        self.attention_html.content = attention_panel(self._attention_sample, 0, head, source)

    def _view_changed(self, _) -> None:
        self._dirty = True
        self._focus_clients(reset_position=True)

    def _client_connected(self, client) -> None:
        print(f"[STEADYBOT LIVE] Browser connected to http://localhost:{self.server.get_port()}", flush=True)
        client.camera.fov = math.radians(float(self.fov.value))
        self._focus_clients(reset_position=True)

    @staticmethod
    def _open_windows_browser(url: str) -> None:
        try:
            import webbrowser

            webbrowser.open(url)
        except OSError as exc:
            print(f"[STEADYBOT LIVE] Open {url} manually ({exc})", flush=True)

    def update(
        self, frame: dict[str, np.ndarray], session: dict[str, Any], *, exact: bool
    ) -> None:
        # Viser properties otherwise become hundreds of individual websocket
        # flushes per display frame.  One atomic transaction preserves 30 FPS
        # motion while keeping the renderer from starving the training process.
        with self.server.atomic():
            self._update_frame(frame, session, exact=exact)

    def _update_frame(
        self, frame: dict[str, np.ndarray], session: dict[str, Any], *, exact: bool
    ) -> None:
        if exact:
            self._last_frame = frame
            self._last_session = session
        self._display_frame = frame
        self._dirty = False
        count = len(frame["env_ids"])
        selected = int(str(self.world.value).split(":", 1)[0])
        overview = self.mode.value == "Overview 4x4"
        world_index = selected
        selected = selected if count > 1 else 0
        start = (selected // 16)*16 if overview else selected
        end = min(count, start+16) if overview else selected+1
        rows = slice(start, end)
        offsets = np.zeros((count, 3), dtype=np.float32)
        if overview:
            offsets[rows] = _visual_offsets(end-start)
        origins = frame["env_origins"]
        if overview and self.land is not None:
            offsets = self.land.overview_offsets(
                frame["body_xpos"][:, self.base_id, :2] - origins[:, :2], offsets)
        body_xpos = frame["body_xpos"] - origins[:, None, :] + offsets[:, None, :]
        mocap_pos = frame["mocap_pos"] - origins[:, None, :] + offsets[:, None, :]
        scene_index = selected-start
        self.scene.show_only_selected = not overview
        self.scene.env_idx = scene_index
        self.scene.update_from_arrays(
            body_xpos[rows], frame["body_xmat"][rows], mocap_pos[rows], frame["mocap_quat"][rows],
            scene_index, qpos=frame["qpos"][rows], qvel=frame["qvel"][rows], ctrl=frame["ctrl"][rows],
        )
        display_now = time.monotonic()
        display_elapsed = display_now - self._last_display_time
        if display_elapsed > 0:
            self.display_fps = 0.9 * self.display_fps + 0.1 / display_elapsed
        self._last_display_time = display_now
        self._focus_clients(reset_position=False)
        scenario_names = session.get("scenario_names", [])
        scenario_ids = frame["task_parameters"][:, 0].astype(int)
        geom_quat = frame["geom_quat"]
        visible_worlds = set(range(start, end)) if overview else {world_index}
        for hidden in getattr(self, "_visible_worlds", set(range(len(self.boxes)))) - visible_worlds:
            if self.land:
                self.land.hide(hidden)
            self.labels[hidden].visible = False
            if self.goals:
                self.goals[hidden].visible = False
            for box in self.boxes[hidden]:
                box.visible = False
        self._visible_worlds = visible_worlds
        for slot in sorted(visible_worlds):
            local = 0 if count == 1 else slot
            if self.land and (not self.task_geom_ids or frame["geom_pos"][local, self.task_geom_ids[0], 2] < -5):
                self.land.show(self.server, slot, body_xpos[local, self.base_id, :2] - offsets[local,:2],
                               offsets[local], overview)
            def surface(xy):
                return self.land.height(xy - offsets[local,:2]) + offsets[local,2] if self.land else np.zeros(xy.shape[:-1])
            label = self.labels[slot]
            goal_active = "goal_active" not in frame or bool(frame["goal_active"][local])
            if not goal_active:
                self.goals[slot].visible=False
                if local==selected:
                    for handle in self.goal_lines.values():
                        handle.visible=False
                    self.trail_key=None
            label.visible = self.show_labels.value
            if label.visible:
                label.position = body_xpos[local, self.base_id] + np.array([0., 0., .65])
                sid = scenario_ids[local]
                scenario = scenario_names[sid] if 0 <= sid < len(scenario_names) else ""
                if "exercise_data" in frame:
                    from .jump_skills import TASKS
                    scenario = TASKS[int(frame["jump_data"][local,18])]
                if "ditch" in frame and frame["ditch"][local, 0]:
                    scenario = "Stairs" if "step_height" in frame and frame["step_height"][local] else "Ditch"
                label.text = (f"env {int(frame['env_ids'][local])} · {scenario}\n"
                              f"episode {int(frame['episode'][local])} · score {frame['episode_reward'][local]:.1f}")
                if overview and "goal_phase" in frame:
                    phase = ("start","straight","turn","stop","burst")[int(frame["goal_phase"][local])]
                    label.text = f"env {int(frame['env_ids'][local])} · {phase}"
                if "goal_error" in frame and goal_active:
                    label.text += f" · target {frame['goal_error'][local]:.2f} m"
                if "leg_roll_deg" in frame and not overview:
                    label.text += f" · hip roll {frame['leg_roll_deg'][local]:+.1f}°"
            if self.goals and "goal_xy" in frame and goal_active:
                marker = self.goals[slot]
                marker.visible = True
                xy = frame["goal_xy"][local] - origins[local,:2] + offsets[local,:2]
                if overview and self.land:
                    delta = xy - body_xpos[local, self.base_id, :2]
                    xy = body_xpos[local, self.base_id, :2] + delta / max(1., np.linalg.norm(delta)/1.05)
                marker.position = (float(xy[0]), float(xy[1]), float(surface(xy)) + .09)
                if local == selected:
                    if "hold_radius" in frame:
                        angles = np.linspace(0, 2*np.pi, 65)
                        circle = np.column_stack((np.cos(angles), np.sin(angles))) * frame["hold_radius"][local] + xy
                        ring = np.column_stack((circle, surface(circle) + .012))
                        start_xy = frame["wheel_xy"][local] - origins[local,:2] + offsets[local,:2]
                        line = np.linspace(start_xy, xy, 128 if self.land else 2)
                        ruler = np.column_stack((line, surface(line) + .012))
                        segments = np.concatenate((np.stack((ring[:-1], ring[1:]), axis=1), np.stack((ruler[:-1], ruler[1:]), axis=1)))
                        self.goal_lines["range"] = self.server.scene.add_line_segments("/studio/goal_range", points=segments.astype(np.float32),
                                                            colors=(255, 170, 72), line_width=2)
                    key = (int(frame["env_ids"][local]), int(frame["episode"][local]), overview, tuple(offsets[local]))
                    if key != self.trail_key:
                        for trail in self.trails:
                            trail.clear()
                        self.trail_key = key
                    for name, trail, point, color in zip(("robot","target"), self.trails,
                            (body_xpos[local,self.base_id,:2], xy), ((89,190,224),(255,134,60))):
                        pos = np.array([*point, surface(point) + .012])
                        if not trail or np.linalg.norm(pos - trail[-1]) > .015:
                            trail.append(pos)
                        points = np.asarray(list(trail) if len(trail) > 1 else [pos,pos], dtype=np.float32)
                        self.goal_lines[name] = self.server.scene.add_line_segments("/studio/trail/"+name,
                            points=np.stack((points[:-1],points[1:]), axis=1), colors=color, line_width=2)
            if not exact and "geom_world_mat" not in frame:
                continue
            for box, geom_id in zip(self.boxes[slot], self.task_geom_ids, strict=True):
                visible = overview or local == selected
                size = frame["geom_size"][local, geom_id]
                geom_position = (
                    frame.get("geom_world_pos",frame["geom_pos"])[local, geom_id] - origins[local] + offsets[local]
                )
                active = float(size.max()) > 0.011 and geom_position[2] > -5.0
                box.visible = bool(visible and active)
                if box.visible:
                    box.position = geom_position
                    if "geom_world_mat" in frame:
                        quat = np.empty(4, dtype=np.float64)
                        mujoco.mju_mat2Quat(quat, frame["geom_world_mat"][local,geom_id].reshape(9).astype(np.float64))
                        box.wxyz = quat
                    else:
                        box.wxyz = geom_quat[local, geom_id]
                    dimensions = 2.0 * size
                    geom_name = mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    ).rsplit("/", 1)[-1]
                    # A flat task uses a large physical floor in every independent
                    # world.  Showing all full-size copies in the tiled overview
                    # makes them overlap into one misleading plane.  Crop only the
                    # display mesh; selected-world view retains the exact geometry.
                    if overview and (
                        geom_name == "floor" or geom_name.endswith("_floor")
                    ):
                        dimensions = dimensions.copy()
                        dimensions[:2] = np.minimum(dimensions[:2], 2.4)
                        if geom_name in ("dsl_near_floor", "dsl_far_floor"):
                            shift = size[0] - dimensions[0] / 2
                            box.position = geom_position + np.array([
                                shift if geom_name == "dsl_near_floor" else -shift, 0., 0.])
                    box.dimensions = tuple(dimensions.tolist())
        # Score panel and labels must display the same replay sample.
        sid = scenario_ids[selected]
        phases = session.get("phase_names", [])
        phase = int(frame["phase_index"][selected]) if "phase_index" in frame else -1
        phase_text = "—"
        if 0 <= sid < len(phases) and 0 <= phase < len(phases[sid]):
            until = session["phase_conditions"][sid][phase]
            phase_text = html.escape(f"{phases[sid][phase]} · {json.dumps(until, ensure_ascii=False)}")

        if bool(frame["terminal"][selected]) and "finished_phase" in frame:
            previous_sid = int(frame["finished_scenario"][selected])
            previous_phase = int(frame["finished_phase"][selected])
            if 0 <= previous_sid < len(phases) and 0 <= previous_phase < len(phases[previous_sid]):
                phase_text += " · previous episode ended in " + html.escape(phases[previous_sid][previous_phase])
        selected_episode = int(frame["episode"][selected])
        selected_reward = float(frame["episode_reward"][selected])
        episode_key = (int(frame["env_ids"][selected]), selected_episode, self.playback.value)
        if self.last_episode != episode_key or not self.history:
            self.velocity_history.clear()
            self.history.clear()
            for history in self.objective_history.values():
                history.clear()
            self.last_episode = episode_key
        if exact:
            self.history.append(selected_reward)
        charts = ""
        for name, columns in self.objective_columns.items():
            value = float(frame["reward_terms"][selected, columns].sum())
            history = self.objective_history[name]
            if exact:
                history.append(value)
            charts += f"<h4>{html.escape(name)}  /  episode reward {value:.3f}</h4>" + _sparkline(history)
        if not charts:
            charts = _sparkline(self.history)
        if "velocity_pair" in frame and not frame["done"][selected]:
            if exact:
                self.velocity_history.append(frame["velocity_pair"][selected].copy())
            if self.velocity_history:
                charts += _velocity_plot(self.velocity_history)
        term_rows = "".join(
            f"<tr><td>{html.escape(name)}</td><td style='text-align:right'>{value:.3f}</td></tr>"
            for name, value in zip(
                session.get("reward_terms", []), frame["reward_terms"][selected], strict=False
            )
            if "training_stage" not in frame or name in (
                "balance", "movement", "direction", "pursuit", "smoothness", "failure_termination"
            )
        )
        selected_counter_values = (
            frame["ppo_counters"][selected] if "ppo_counters" in frame else []
        )
        counter_rows = "".join(
            f"<tr><td>{html.escape(name)}</td><td style='text-align:right'>{value:.3f}</td></tr>"
            for name, value in zip(
                session.get("counter_names", []), selected_counter_values,
                strict=False,
            )
        )
        status = html.escape(str(session.get("status", "running")))
        if status == "finished":
            state_notice = (
                "<div style='padding:10px;margin-bottom:8px;background:#7a3f00;"
                "color:white;border-radius:6px'><b>TRAINING FINISHED</b><br>"
                "The live stream has ended. Start a "
                "new steadybot-train run without <code>--max-iterations 1</code> to "
                "watch continuous learning.</div>"
            )
        elif status == "evaluating":
            state_notice = (
                "<div style='padding:8px;background:#305270;color:white;border-radius:6px'>"
                "<b>CHECKPOINT EVALUATION</b><br>Training will resume automatically.</div>"
            )
        elif status == "fault":
            state_notice = (
                "<div style='padding:10px;margin-bottom:8px;background:#8b1e2d;"
                "color:white;border-radius:6px'><b>TRAINING FAULTED</b><br>"
                "The last valid frame is shown. Check the training terminal."
                "</div>"
            )
        else:
            state_notice = (
                "<div style='padding:8px;margin-bottom:8px;background:#176b3a;"
                "color:white;border-radius:6px'><b>LIVE · UPDATING</b></div>"
            )
        if not hasattr(self, "_last_falls"):
            self._last_falls = {}
        world_id = int(frame["env_ids"][selected])
        if "fall_info" in frame and frame["fall_info"][selected, 0] and frame["done"][selected]:
            self._last_falls[world_id] = fall_description(frame["fall_info"][selected])
        if world_id in self._last_falls:
            state_notice += f"Last observed fall · {self._last_falls[world_id]}<br>"
        state_notice += f"Episode step {int(frame['episode_step'][selected])}<br>"
        training_label = _reach_label(frame) or ("Jump mix" if "jump_mix" in frame else session["task_id"])
        if "ditch" in frame:
            active, width, cue, rate, mixed, *flight = frame["ditch"][selected]
            training_label = "MOPD" if mixed else "Ditch"
            step = frame["step_height"][selected] if "step_height" in frame else 0
            if step and not mixed:
                training_label = "Stairs"
            if "joint_course" in frame:
                count, total, target, yaw_limit, streak, windows = frame["joint_course"]
                training_label = "Jump Mix + Ditch · PPO + MOPD"
                stairs = int(frame["stairs_count"][0]) if "stairs_count" in frame else 0
                if stairs:
                    training_label = "Jump Mix + Ditch + Stairs · PPO + MOPD"
                state_notice += (
                    f"Jump Mix {int(total-count):,} · Ditch {int(count)-stairs:,} · Stairs {stairs:,}<br>"
                    f"Ditch gate {target*100:.0f} cm · ±{yaw_limit:.0f}° · "
                    f"Passed windows {int(streak)}/{int(windows)}<br>"
                )
                if "ditch_solo" in frame:
                    trials, update, measured, wins, sampled, interval = frame["ditch_solo"]
                    required = int(np.ceil(float(frame["ditch_gate"][1]) * trials))
                    result = (f"{int(wins)}/{int(trials)} at {measured*100:.0f} cm · Update {int(update)}"
                              if wins >= 0 else "Awaiting first evaluation")
                    state_notice += (
                        f"Solo stops · {result}<br>"
                        f"Need {required}/{int(trials)} stops · Evaluated every {int(interval)} updates<br>"
                    )
                    if sampled >= 0:
                        state_notice += f"PPO stops {sampled:.1%} · Diagnostic only<br>"
            if active:
                obstacle = (f"2 steps · Rise {step*100:.1f} cm · Tread {width*100:.0f} cm"
                            if step else f"Ditch {width*100:.0f} cm")
                if not step and "ditch_solo" in frame and "joint_course" in frame:
                    obstacle += " · Preview" if width > target else " · Replay" if width < target else ""
                state_notice += f"{obstacle} · Jump cue issued {bool(cue)}<br>"
                if step and "stair_edge" in frame:
                    edge = int(frame["stair_edge"][selected])
                    state_notice += f"Target riser {edge}/2"
                    if "stair_limit" in frame:
                        state_notice += f" · Current maximum {100*frame['stair_limit'][0]:.0f} cm"
                    state_notice += "<br>"
                if "ditch_command" in frame:
                    distance, actor_z, pending = frame["ditch_command"][selected]
                    state_notice += (
                        f"Near edge {distance*100:.1f} cm · Actor |XY| {frame['command_radius'][selected]:.3f} · Z {actor_z:.3f}<br>"
                        f"Timing bonus pending landing {pending:.2f}<br>"
                    )
                if "ditch_target_speed" in frame:
                    state_notice += f"Run-up target {frame['ditch_target_speed'][selected]:.2f} m/s<br>"
                if "ditch_stop" in frame:
                    crossed, edge, held, required, speed, yaw = frame["ditch_stop"][selected]
                    ditch_phase = "Brake" if crossed else ("Edge recovery" if edge > 0 else "Cross")
                    state_notice += (
                        f"{ditch_phase} · Edge time left {0 if crossed else edge:.2f} s · Hold {held:.2f}/{required:.2f} s<br>"
                        f"XY {speed:.2f} m/s · Yaw {yaw:+.2f} rad/s<br>"
                    )
                if flight:
                    lead, help_used, vx, vz, clearance, rise = flight
                    state_notice += (
                        f"Cue {lead*100:.1f} cm · Push help {help_used:.0%}<br>"
                        f"Takeoff X {vx:.2f} · COM Z {vz:.2f} m/s<br>"
                        f"Wheel clearance {clearance*100:.1f} cm · COM rise after lift {rise*100:.1f} cm<br>"
                    )
                    if "ditch_wheel_delta" in frame and not step:
                        delta = frame["ditch_wheel_delta"][selected]
                        state_notice += f"Extra wheel command per side {delta:+.2%} of torque limit<br>"
                if "ditch_solo" not in frame and "ditch_gate" in frame and not (step and mixed):
                    trials, threshold = frame["ditch_gate"]
                    required = int(np.ceil(float(threshold) * int(trials)))
                    result = str(round(rate * trials)) if rate >= 0 else "–"
                    state_notice += f"PPO window {result}/{int(trials)} · Need {required} stops<br>"
                elif "ditch_solo" not in frame and rate >= 0 and not (step and mixed):
                    state_notice += f"Solo success {rate:.1%}<br>"
        self.stats.content = (
            state_notice
            +
            f"<b>LIVE TRAINING · {html.escape(training_label)}</b><br>"
            f"state: {status} · iteration: {int(frame['iteration'][0])}<br>"
            f"total world steps: {int(frame['total_steps'][0]):,}<br>"
            f"aggregate training steps/s: {float(frame['training_fps'][0]):,.0f}<br>"
            f"sampled states/s per world: {self.snapshot_fps:.1f} · server scene updates/s: {self.display_fps:.1f}<br>"
            f"world {int(frame['env_ids'][selected])} · episode {selected_episode} · phase {phase_text}<br>"
            f"<span data-steadybot-timestamp='{frame['snapshot_time'][0]}' data-steadybot-step='{int(frame['total_steps'][0])}'>"
            f"{self.playback.value}</span><br>"
            f"dropped snapshots: "
            f"{int(frame['dropped_frames'][0])}<br>"
            f"env step: {float(frame.get('env_step_ms', [0])[0]):.1f} ms · "
            f"PPO update: {float(frame.get('ppo_update_ms', [0])[0]):.1f} ms<br>"
            f"snapshot copy: {float(frame.get('snapshot_copy_ms', [0])[0]):.1f} ms<br>"
            f"completed episode mean: {float(frame['completed_mean'][0]):.3f}"
        )
        signals = _tilt_status(frame, selected) + _reach_conditions(frame, selected) + _motion_recovery(frame, selected)
        if "pitch_guard" in frame:
            sine, penalty, fraction = frame["pitch_guard"][selected]
            pitch = np.degrees(np.arcsin(np.clip(sine, -1, 1)))
            signals += (f"<p>Pitch (+ forward) {pitch:+.1f}° | Motion credit {fraction:.0%}<br>"
                        f"Pitch guard/step {penalty:+.5f} (included in pitch)</p>")
        if "uphill_balance" in frame:
            grade, threshold, offset, target, bonus, active = frame["uphill_balance"][selected]
            signals += (f"<p><b>Uphill balance · {'active' if active else 'off'}</b><br>"
                        f"Forward grade {grade:+.1f}° · Pitch threshold {threshold:.1f}°<br>"
                        f"COM vs support {offset:+.1f} mm · Target {target:+.1f} mm<br>"
                        f"COM reward/step {bonus:+.5f}</p>")
        if "climb_load" in frame and "mit_delivered" in frame:
            load, delay = frame["climb_load"][selected]
            request = frame["mit_diag"][selected, 2::4, 2].mean()
            actual = frame["mit_delivered"][selected, 2::4].mean()
            signals += (f"<p><b>Uphill torque · signed mean per wheel</b><br>"
                        f"Estimated gravity load {load:.3f} Nm · Slow climb {delay:.2f} s<br>"
                        f"Requested {request:+.3f} · Delivered {actual:+.3f} Nm<br>"
                        f"Delivered minus gravity {actual-load:+.3f} Nm</p>")
        if "climb_assist" in frame:
            load, prepare = frame["climb_assist"][selected]
            signals += (f"<p>Climb response {load:.0%} · Forward boost reduction {prepare:.0%}</p>")
        if "slope_alignment" in frame:
            slope, tilt, penalty = frame["slope_alignment"][selected]
            angle, error = np.degrees(np.arccos(np.clip([slope, tilt], -1, 1)))
            signals += (f"<p>Ground slope {angle:.1f}° | Tilt from horizontal {error:.1f}°<br>"
                        f"Slope penalty/step {penalty:+.5f}</p>")
        if "requested_action" in frame:
            signals += (f"<p>Tilt {frame['tilt_deg'][selected]:.1f} deg | Height {frame['base_height'][selected]:.3f} m</p>"
                       f"<p>Requested {np.round(frame['requested_action'][selected],2)}<br>"
                       f"Applied {np.round(frame['applied_action'][selected],2)}</p>")
        if "hardware" in frame:
            from .universal_view import dashboard
            signals += dashboard(frame, selected, self.front_only_updates)
            if self.attention_head is not None and exact:
                # Bound SVG traffic independently of simulation and replay FPS.
                key = (int(frame["env_ids"][selected]), self.playback.value)
                now = time.monotonic()
                if self._attention_sample is None or (
                    not self.freeze_attention.value
                    and (key != self._attention_key or now >= self._next_attention)
                ):
                    self._show_attention(frame, selected)
                    self._attention_key = key
                    self._next_attention = now + 0.2
        if "oscillation" in frame:
            osc = frame["oscillation"][selected]
            signals += f"<p><b>Action oscillation |Δ²| · L / R</b> · weight {osc[8]:.0%}"
            for k, name in enumerate(("Hip", "Knee", "Wheel", "Roll")):
                signals += f"<br>{name} {osc[k]:.3f} / {osc[k+4]:.3f}"
            signals += f"<br>Penalty/step {-osc[9]:+.6f}</p>"
        if "mit_diag" in frame:
            signals += "<p>MIT | goal / actual / error (deg) | requested / delivered (Nm)<br>"
            for motor, name in enumerate(("L hip", "L knee", "L wheel", "L roll" if "hardware" in frame else "Roll", "R hip", "R knee", "R wheel","R roll")[:frame["mit_diag"].shape[1]]):
                goal, actual, effort, saturated = frame["mit_diag"][selected, motor]
                delivered = frame["mit_delivered"][selected, motor]
                angles = "" if motor in (2, 6) else (
                    f"{math.degrees(goal):+.1f} / {math.degrees(actual):+.1f} / "
                    f"{math.degrees(goal - actual):+.1f} | ")
                if motor in (2,6) and "hardware" in frame and "wheel_torque" not in frame:
                    angles=f"{goal:+.2f} / {actual:+.2f} rad/s | "
                signals += f"{name} {angles}{effort:+.2f} / {delivered:+.2f} {'LIMIT' if saturated else ''}<br>"
            signals += "</p>"
        if "wheel_components" in frame:
            signals += "<p><b>Wheel PI · Nm</b> | P / I / requested / delivered<br>"
            for side, index in enumerate((2, 6)):
                p, integral = frame["wheel_components"][selected, side]
                req = frame["mit_diag"][selected, index, 2]
                out = frame["mit_delivered"][selected, index]
                signals += f"{'LR'[side]} {p:+.3f} / {integral:+.3f} / {req:+.3f} / {out:+.3f}<br>"
            signals += "</p>"
        if "terrain_motion" in frame:
            along, stopped, rollback, slip, cost = frame["terrain_motion"][selected]
            signals += (f"<p>Along command {along:+.3f} m/s<br>Stopped {stopped:.2f} s · "
                        f"Uphill rollback {rollback:.2f} s · Slip {slip:.2f} s<br>"
                        f"Rollback cost/step {cost:.5f}</p>")
        if "contact_points" in frame:
            points = frame["contact_points"][selected][frame["contact_mask"][selected] > 0]
            points = points - origins[selected] + offsets[selected]
            self.server.scene.add_point_cloud("/selected_contacts", points=(points if self.contacts.value else points[:0]).astype(np.float32),
                colors=np.array([255,90,35], dtype=np.uint8), point_size=0.015)
        if self.land:
            pos = frame["body_xpos"][selected,self.base_id] - origins[selected]
            h = self.land.height(pos[:2])
            slope = np.linalg.norm(self.land.height(pos[:2] + np.eye(2)*.1) - h) / .1
            surface = "Flat" if "reach_flat" in frame else (
                f"zone {int(frame['land_region'][selected])+1}/{5 if 'hardware' in frame else 4}"
            )
            signals += (f"<p>Map 256 x 256 m | {surface}"
                        f"<br>XY {pos[0]:.1f}, {pos[1]:.1f} m | slope {math.degrees(math.atan(slope)):.1f} deg"
                        f"<br>Height above ground {pos[2]-h:.3f} m</p>")
        if "fall" in frame and frame["fall"][selected]:
            signals += "<p>Fall detected</p>"
        if "last_outcome" in frame:
            from .mdp import OUTCOMES
            signals += f"<p>Last reset: {OUTCOMES[int(frame['last_outcome'][selected])]}</p>"
        if "step_terms" in frame:
            radial = frame["approach_speed"][selected]
            state = ("holding" if frame["hold_seconds"][selected] > 0 else
                     "braking" if frame["braking"][selected] else
                     "approaching" if radial > .01 else "retreating" if radial < -.01 else "stationary")
            signals += f"<p>{state} | Closest {frame['best_distance'][selected]:.3f} m</p>"
            active_terms = {"balance", "movement", "direction", "pursuit", "smoothness", "failure_termination"}
            signals += "<p>Current step: " + " · ".join(
                f"{html.escape(name)} {val:+.5f}" for name, val in
                zip(session["reward_terms"], frame["step_terms"][selected]) if name in active_terms) + "</p>"
        if "hold_seconds" in frame:
            signals += (f"<p>Step reward {frame['instant_reward'][selected]:+.4f} | "
                        f"Episode reward {selected_reward:+.3f} | "
                        f"Hold {frame['hold_seconds'][selected]:.2f} / {frame['hold_required'][selected]:.2f} s</p>")
            signals += _hold_status(frame, selected)
        if "goal_error" in frame and "hold_speed" not in frame and ("goal_active" not in frame or frame["goal_active"][selected]):
            signals += f"<p>Target distance: {frame['goal_error'][selected]:.2f} m</p>"
        if "training_stage" in frame:
            origin = (frame["wheel_xy"][selected] if "wheel_xy" in frame
                      else frame["body_xpos"][selected,self.base_id,:2])
            dx, dy = frame["goal_xy"][selected] - origin
            rotation = frame["body_xmat"][selected,self.base_id].reshape(3,3)
            bearing = math.atan2(dy,dx) - math.atan2(rotation[1,0],rotation[0,0])
            bearing_deg = (math.degrees(bearing) + 180) % 360 - 180
            signals += (f"<p>Stage {int(frame['training_stage'][selected])} | "
                        f"Forward {frame['forward_speed'][selected]:+.2f} m/s | "
                        f"Command {frame['command'][selected,0]:+.2f} m/s | "
                        f"Turn command {frame['command'][selected,2]:+.2f} rad/s | "
                        f"Target bearing {bearing_deg:+.0f}°</p>")
        if "travel_xyz" in frame and "actual_yaw_rate" in frame:
            x, y, z = frame["travel_xyz"][selected]
            length = math.hypot(x, y, z)
            rate = frame["actual_yaw_rate"][selected]
            if length == 0:
                status = "Stop requested"
            elif abs(y) <= .035 * length and x > 0:
                status = "Aligned"
            elif abs(rate) < .05 or abs(y) < 1e-6 * length:
                status = "No clear turn"
            else:
                status = "Turning toward target" if y * rate > 0 else "Turning away from target"
            signals += (f"<p>XYZ ({x:+.3f}, {y:+.3f}, {z:+.3f}) | Length {length:.3f}<br>"
                        f"Actual yaw {rate:+.2f} rad/s | <strong>{status}</strong></p>")
        if _reach_label(frame) and "exercise_rewards" in frame:
            signals += "<p>Step: " + " / ".join(
                f"{k} {v:+.4f}" for k, v in zip(session["reward_terms"], frame["exercise_rewards"][selected])
                if abs(v) > 1e-6) + "</p>"
        elif "jump_data" in frame:
            j = frame["jump_data"][selected]
            phase = ("Idle","Crouch","Thrust","Flight","Landing","Recovery")[int(j[6])]
            if "rise_data" in frame and int(j[18]) == 9:
                r = frame["rise_data"][selected]
                phase = ("Lower", "Support", "Lift", "Balance")[int(r[0])]
                checks = (("body clearance", r[6]), ("both wheels", j[44] and j[45]),
                          ("tilt", r[9] > .99), ("height", abs(j[4]-.2) <= .015),
                          ("XY speed", r[7] <= .1), ("yaw", abs(r[8]) <= .25),
                          ("vertical speed", abs(j[7]) < .18))
                blockers = ", ".join(name for name, ok in checks if not ok)
                signals += (f"<h3>Get Up · {phase} · attempt {int(r[1])+1}</h3>"
                            f"Time {r[2]:.2f} / 10 s · Hold {r[3]:.2f} / 1 s<br>"
                            f"Grace {r[4]:.2f} / 0.10 s · Best hold {r[10]:.0%}<br>"
                            f"Waiting for {blockers or 'hold time'}<br>"
                            f"XY {r[7]:.3f} m/s · Yaw {r[8]:+.2f} rad/s<br>"
                            f"First stand bonus {'earned' if r[5] else 'pending'}<br>"
                            f"Step · progress and time {r[11]:+.4f} · effort {r[12]:+.4f} · "
                            f"success {r[13]:+.2f} · timeout {r[14]:+.2f}<br>")
            if "jump_guide" in frame:
                guide=frame["jump_guide"][selected]
                reason=("none","shallow crouch","no lift","recovery timeout","no support","fall")[int(guide[2])]
                signals += (f"<p>Phase time {guide[0]:.2f} s | Assist {guide[1]:.0%}<br>"
                            f"Depth {guide[3]:.0%} | Knee speed {guide[4]:+.2f} rad/s<br>"
                            f"Last failure: {reason}</p>")
                signals+="<p>Joint ° · reference / requested / actual<br>"+"<br>".join(
                    f"{name} {guide[5+i]:+.1f} / {guide[9+i]:+.1f} / {guide[13+i]:+.1f}"
                    for i,name in enumerate(("L hip","L knee","R hip","R knee")))+"</p>"
                if "pose_hold" in frame:
                    stats=frame["pose_stats"]
                    hold=frame["pose_hold"][selected]
                    rates=[f"{v:.1%}" if v>=0 else "pending" for v in stats[2:]]
                    signals+=("<p>Pose · stage · scheduled / solo<br>"
                              f"Crouch {int(stats[0])}/5 · {rates[0]} / {rates[2]}<br>"
                              f"Extend {int(stats[1])}/5 · {rates[1]} / {rates[3]}</p>")
                    if hold[0]:
                        names=("height","tilt","XY speed","rotation","wheel contact","settling","transition")
                        blockers=[name for name,ok in zip(names,hold[3:10]) if not ok]
                        if not blockers and hold[2]<.999:
                            blockers.append("hold time")
                        mode="solo probe" if hold[1] else f"stage {int(hold[10])}"
                        signals+=(f"<p>{mode} · Hold {hold[2]:.2f} / 1 s<br>"
                                  f"{', '.join(blockers) or 'Held'}</p>")
                if guide[17]>=0 and "ditch" not in frame:
                    signals+=f"<p>Lift {guide[17]:.1%} | Stable {guide[18]:.1%} | Accurate {guide[19]:.1%}</p>"
            outcome = (f"Ditch success {j[16]:.1%}" if "ditch" in frame
                       else f"Successful jumps {j[16]:.1%} | Falls {j[17]:.1%}")
            signals += (f"<p>XYZ ({j[0]:+.2f}, {j[1]:+.2f}, {j[2]:.2f}) | XY {j[3]:.2f}<br>"
                        f"{phase} | Base {j[4]:.3f} / {j[5]:.3f} m<br>"
                        f"Vz {j[7]:+.2f} m/s | Flight {j[8]:.2f} s<br>"
                        f"COM rise {j[9]:.3f} / {j[10]:.3f} m<br>"
                        f"Contact L {int(j[11])} R {int(j[12])}<br>"
                        f"Takeoff {j[13]:+.3f} | Apex {j[14]:+.3f} | Landing {j[15]:+.3f}<br>"
                        f"{outcome}</p>")
            if len(j) >= 35:
                from .jump_skills import SKILLS
                from .jump_skills import TASKS
                task = TASKS[int(j[18])]
                if j[19]:
                    task = "Return from crouch"
                rates = " | ".join(f"{key} {v:.0%}" for key,v in zip(SKILLS,j[23:30]) if v>=0)
                if "stand_eval" in frame:
                    rates = "PPO rollout · " + rates if rates else ""
                recovery = ", ".join(f"{key} +{v:.0f} pp" for key,v in zip(SKILLS,j[30:35]) if v>0)
                title = _reach_label(frame) or f"Stage {int(j[22])}/5 | {task}"
                signals += (f"<p><b>{title}</b><br>"
                            f"Height error {(j[4]-j[5])*1000:+.1f} mm | Impact {j[20]:.2f} m/s<br>"
                            f"Preload {j[21]:+.3f}<br>{rates or 'Measuring skills...'}<br>"
                            f"Recovery: {recovery or 'none'}</p>")
            if len(j) >= 40:
                status = "Moving command" if j[3] > 1e-5 else ("Still" if j[39] else "Not still")
                signals += (f"<p><b>{status}</b> | XY speed {j[36]:.3f} m/s | Yaw {j[35]:+.2f} rad/s<br>"
                            f"Spin/step {j[37]:+.4f} | Drift/step {j[38]:+.4f}</p>")
            if len(j) >= 43:
                signals += (f"<p>Roll/step {j[40]:+.5f} | Pitch/step {j[41]:+.5f}<br>"
                            f"Posture credit {j[42]:.1%}</p>")
            if len(j) >= 47:
                tilt_deg = np.degrees(np.arccos(np.clip(j[43], -1, 1)))
                signals += (f"<p>Tilt {tilt_deg:.2f} deg | Support L {int(j[44])} R {int(j[45])}<br>"
                            f"<b>Step reward {j[46]:+.5f}</b></p>")
            if "exercise_data" in frame:
                from .jump_skills import TASKS, EXTRA
                left,cmd,speed,angle,match,hold,target_speed=frame["exercise_data"][selected]
                signals += (f"<p>Remaining {left:.1f} s | XY {speed:.2f} / {cmd:.2f} m/s<br>"
                            f"Bearing {angle:+.1f} deg | Match {match:.0%}</p>")
                if frame["goal_active"][selected]:
                    signals+=f"<p>Target speed {target_speed:.2f} m/s | Hold {hold:.2f} s</p>"
                signals+="<p>Worlds: "+" / ".join(f"{k} {v:.1%}" for k,v in zip(TASKS,frame["exercise_mix"]) if v or "hardware" not in frame)+"</p>"
                signals+="<p>Success: "+" / ".join(f"{k} {v:.1%}" for k,v in zip(EXTRA,frame["exercise_rates"]) if v>=0)+"</p>"
                signals+="<p>Step: "+" / ".join(f"{k} {v:+.4f}" for k,v in zip(session["reward_terms"],frame["exercise_rewards"][selected]) if abs(v)>1e-6)+"</p>"
        if "body_roll_deg" in frame:
            signals += (f"<p>Body roll {frame['body_roll_deg'][selected]:+.1f}° | "
                        f"Pitch {frame['body_pitch_deg'][selected]:+.1f}°<br>"
                        f"Roll penalty/step {-frame['roll_cost_step'][selected]:.5f} | "
                        f"Movement &amp; pursuit credit {frame['roll_scale'][selected]:.0%}</p>")
        if "stall_seconds" in frame:
            signals += (f"<p>Stall {frame['stall_seconds'][selected]:.2f} s | "
                        f"Progress (0.5 s) {100 * frame['progress_window'][selected]:+.1f} cm | "
                        f"Stall penalty/step {-frame['stall_cost'][selected]:.5f}</p>")
        if "reach_speed_weight" in frame:
            signals += (f"<p>Progress weight {frame['reach_progress_weight'][selected]:.2f} | "
                        f"Speed weight {frame['reach_speed_weight'][selected]:.2f} | "
                        f"Useful starts {frame['reach_start_rate'][0]:.1%} | "
                        f"Optimizer LR {frame['optimizer_lr'][0]:.2g}</p>")
        if "goal_phase" in frame:
            phase = ("start", "straight", "turn", "stop", "burst")[int(frame["goal_phase"][selected])]
            signals += (f"<p>{phase} | Target {frame['goal_speed'][selected]:.2f} m/s"
                        f" | Approach {frame['approach_speed'][selected]:+.2f} m/s"
                        f" | Lost {frame['lost_seconds'][selected]:.1f} s</p>")
        if "target_speed" in frame:
            signals += (f"<p>Surface speed m/s: target {np.round(frame['target_speed'][selected],2)}"
                        f" / measured {np.round(frame['body_speed'][selected],2)}</p>")
        self.score.content = (
            (f"<h3>env {int(frame['env_ids'][selected])}</h3>" if "tilt_guard" in frame else
             f"<h3>env {int(frame['env_ids'][selected])}: score {selected_reward:.3f}</h3>")
            + signals + charts
            + f"<table style='width:100%'>{term_rows}</table>"
            + (f"<h4>Custom PPO counters</h4><table style='width:100%'>{counter_rows}</table>"
               if counter_rows else "")
        )

    def run(self) -> None:
        print(
            f"[STEADYBOT LIVE] Browser viewer: http://localhost:{self.server.get_port()}\n"
            "[STEADYBOT LIVE] This process only renders shared-memory snapshots; CUDA is disabled.",
            flush=True,
        )
        current = None
        frames = deque()
        clip = []
        clip_times = []
        replay_key = None
        replay_index = -1
        started = next_display = next_age = 0.0
        last_status = None
        arrivals = deque(maxlen=32)
        terminal_without_clients_since = None
        replay_path = self.reader.session_path.with_name("replay.npz")
        try:
            while True:
                frame, session = self.reader.read()
                now = time.monotonic()
                if frame is not None:
                    current = frame
                    # Bound recording by both sample count and memory (64 MiB).
                    capacity = min(300, max(2, (64 << 20) // sum(v.nbytes for v in frame.values())))
                    frames.append(frame)
                    while len(frames) > capacity:
                        frames.popleft()
                    arrivals.append(now)
                    if len(arrivals) > 1:
                        self.snapshot_fps = (len(arrivals)-1) / max(1e-6, now-arrivals[0])
                status = session.get("status")
                if status in {"finished", "fault"} and last_status != status and current is not None:
                    if len(frames) >= 2:
                        tmp = replay_path.with_suffix(f".{os.getpid()}.tmp")
                        with tmp.open("wb") as file:
                            np.savez(file, **{name: np.stack([f[name] for f in frames]) for name in current})
                        tmp.replace(replay_path)
                    elif replay_path.is_file():
                        with np.load(replay_path, allow_pickle=False) as archive:
                            fields = {name: archive[name] for name in archive.files}
                        frames = deque({k: v[i] for k, v in fields.items()}
                                       for i in range(len(fields["episode"])))
                key = (self.playback.value, self.world.value, self.mode.value, self._clip_version)
                changed = key != replay_key
                replay_key = key
                if current is not None and key[0] == "Live":
                    if frame is not None or self._dirty or status != last_status:
                        self.update(current, session, exact=True)
                elif current is not None:
                    world = int(key[1].split(":", 1)[0])
                    if changed or not clip or len(clip) == 1 and frame is not None:
                        samples = replay_clip(frames, world, key[2] == "Overview 4x4")
                        clip = [sample for _, sample in samples]
                        dt = float(session.get("step_dt", 0.02))
                        clip_times = [(step-samples[0][0])*dt for step, _ in samples]
                        started = next_display = now
                        replay_index = -1
                    if now >= next_display:
                        duration = clip_times[-1]
                        elapsed = (now-started) % duration if duration > 0 else 0.0
                        idx = max(0, bisect_right(clip_times, elapsed)-1)
                        shown = clip[idx]
                        if idx+1 < len(clip):
                            alpha = (elapsed-clip_times[idx])/(clip_times[idx+1]-clip_times[idx])
                            shown = interpolate_training_frame(clip[idx], clip[idx+1], alpha)
                        self.update(shown, session, exact=idx != replay_index or changed)
                        replay_index = idx
                        next_display = now+1/30 if idx+1 < len(clip) else math.inf
                if now >= next_age and self._display_frame is not None:
                    age = max(0, time.time()-float(self._display_frame["snapshot_time"][0]))
                    if key[0] == "Live":
                        self.age.content = f"Displayed snapshot age **{age:.1f} s**"
                    elif len(clip) > 1:
                        self.age.content = f"Replay 1× · looping **{clip_times[-1]:.2f} s** · {len(clip)} recorded states"
                    else:
                        self.age.content = "Replay requires two distinct recorded steps in one episode."
                    next_age = now + .5
                last_status = status
                terminal = session.get("status") in {"finished", "fault"}
                if (
                    terminal
                    and os.getenv("STEADYBOT_LIVE_AUTO_VIEWER") == "1"
                    and not self.server.get_clients()
                ):
                    terminal_without_clients_since = terminal_without_clients_since or time.monotonic()
                    if time.monotonic() - terminal_without_clients_since >= 30.0:
                        print("[STEADYBOT LIVE] Auto viewer exited after terminal session.", flush=True)
                        break
                else:
                    terminal_without_clients_since = None
                if terminal and frame is None and self.playback.value == "Live":
                    time.sleep(0.25)
                else:
                    time.sleep(0.005)
        except KeyboardInterrupt:
            pass




def run_native(reader: LiveSnapshotReader) -> None:
    import mujoco.viewer
    model = mujoco.MjModel.from_binary_path(reader.session["model_path"])
    data = mujoco.MjData(model)
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            print("[STEADYBOT LIVE] Native viewer shows exact selected training world 0.", flush=True)
            while viewer.is_running():
                frame, _ = reader.read()
                if frame is not None:
                    for key in ("geom_pos","geom_quat","geom_size","geom_friction"):
                        getattr(model,key)[:] = frame[key][0]
                    for key in ("qpos","qvel","ctrl","mocap_pos","mocap_quat"):
                        getattr(data,key)[:] = frame[key][0]
                    mujoco.mj_forward(model,data)
                viewer.sync()
                time.sleep(0.01)
    except Exception as exc:
        raise RuntimeError("Native MuJoCo GLFW window could not be opened on Windows. Use the default Viser backend or update the GPU driver.") from exc
