"""Read-only, run-level diagnostics for the spring-paw viewer."""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np


_WINDOW = 150
_ROOT = Path(__file__).resolve().parents[4]


def _read_rows(path, rows, offset=0, through=None):
    """Keep the offset before an unfinished line, even on a split UTF-8 write."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict) or type(row.get("iteration")) is not int:
                    continue
                if through is not None and row["iteration"] > through:
                    break
                if rows and rows[-1]["iteration"] >= row["iteration"]:
                    continue
                rows.append(row)
    except OSError:
        pass
    return offset


class _History:
    def __init__(self, directory):
        self.path = Path(directory) / "metrics.jsonl"
        self.rows = deque(maxlen=_WINDOW)
        self.offset = None
        self.cfg = None

    def poll(self):
        # A resume creates a new run directory. Keep only the parent updates
        # represented by the resumed weights, even if it trained past that point.
        if self.cfg is None:
            try:
                cfg = json.loads(self.path.with_name("training.json").read_bytes())
            except (OSError, ValueError):
                cfg = None
            if isinstance(cfg, dict):
                self.cfg = cfg
                self.offset = None
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            size = 0
        except OSError:
            return
        if self.offset == size:
            return
        if self.offset is None or size < self.offset:
            self.rows.clear()
            self.offset = 0
            source = (self.cfg or {}).get("resume")
            if isinstance(source, str):
                model = _ROOT / source
                suffix = model.stem.removeprefix("model_")
                if model.stem.startswith("model_") and suffix.isdecimal():
                    _read_rows(model.parent / "metrics.jsonl", self.rows, through=int(suffix))
        if size:
            self.offset = _read_rows(self.path, self.rows, self.offset)


def _number(record, key):
    value = record.get(key)
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _fmt(record, key, spec=".4f"):
    value = _number(record, key)
    return format(value, spec) if value is not None else "—"


def _summary(r):
    episodes, timeouts = _number(r, "episodes"), _number(r, "timeouts")
    summary = [
        f"**Completed update {r['iteration']:,}** · mean reward/step {_fmt(r, 'mean_reward', '+.5f')}",
        f"Both paws down {_fmt(r, 'both_supported', '.1%')} of steps · height {_fmt(r, 'height_m', '.3f')} m",
        f"Forward {_fmt(r, 'forward_m_s')} / requested {_fmt(r, 'command_m_s')} m/s · all worlds",
        f"Speed cap {_fmt(r, 'speed_cap', '.3f')} m/s",
    ]
    if episodes and timeouts is not None:
        summary.append(f"**{episodes:,}** episodes ended · {timeouts:,} timeouts · "
                       f"{episodes - timeouts:,} falls or invalid states ({1 - timeouts / episodes:.1%})")
    elif episodes == 0:
        summary.append("No episodes ended in this rollout")
    if _number(r, "walk_fraction"):
        summary.extend([
            f"**Walk only** · {_fmt(r, 'walk_fraction', '.1%')} of samples",
            f"Forward {_fmt(r, 'walk_forward_m_s')} / requested {_fmt(r, 'walk_command_m_s')} m/s",
            f"Single support {_fmt(r, 'walk_single_support', '.1%')} · "
            f"{_fmt(r, 'walk_steps_s', '.2f')} alternating steps/s",
            f"Pad slip {_fmt(r, 'walk_slip_m_s')} m/s · lifted pads count as zero",
        ])
    if _number(r, "walk_assist") is not None:
        scales = f"Walk residual PPO · actual mean {_fmt(r, 'walk_assist', '.1%')} of reference"
        if _number(r, "walk_correction") is not None:
            scales += f" · policy scale {_fmt(r, 'walk_correction', '.1%')}"
        summary.append(scales)
    if _number(r, "walk_fraction"):
        if _number(r, "assistance") is not None:
            schedule = f"Global assistance before speed-dependent limits · {_fmt(r, 'assistance', '.1%')}"
            if _number(r, "next_assistance") is not None:
                schedule += f" → {_fmt(r, 'next_assistance', '.1%')} next update"
            summary.append(schedule)
        elif _number(r, "next_assistance") is not None:
            summary.append(f"Regular assistance scheduled for next update · {_fmt(r, 'next_assistance', '.1%')}")
        minimal = _number(r, "walk_minimal_fraction")
        # Slow commands can occur in either assistance group.
        groups = []
        if minimal is not None:
            groups.extend([("minimal", "Minimal", minimal), ("regular", "Regular", 1 - minimal)])
        groups.append(("slow", "Slow targets · both groups", _number(r, "walk_slow_fraction")))
        for group, label, fraction in groups:
            if fraction is None or fraction <= 0:
                continue
            prefix = f"walk_{group}_"
            summary.append(
                f"**{label}** · {fraction:.1%} of Walk samples · "
                f"actual assistance {_fmt(r, prefix + 'assist', '.1%')}  \n"
                f"Forward {_fmt(r, prefix + 'forward_m_s', '.3f')} / "
                f"requested {_fmt(r, prefix + 'command_m_s', '.3f')} m/s · "
                f"{_fmt(r, prefix + 'steps_s', '.2f')} steps/s"
            )
    if _number(r, "walk_overspeed_m_s") is not None:
        summary.append(f"Mean positive speed excess {_fmt(r, 'walk_overspeed_m_s')} m/s · "
                       f"{_fmt(r, 'walk_overspeed_fraction', '.1%')} of Walk steps above tolerance")
    if _number(r, "walk_rock_rad_s") is not None:
        summary.append(f"Walk roll / pitch rate RMS · {_fmt(r, 'walk_rock_rad_s')} rad/s")
    if _number(r, "walk_abs_y_m") is not None:
        summary.append(f"Mean absolute offset {_fmt(r, 'walk_abs_y_m')} m · "
                       f"heading error {_fmt(r, 'walk_abs_yaw_deg', '.2f')}°")
    return "\n\n".join(summary)


def _optimization(r, cfg):
    steps = _number(r, "optimizer_steps")
    batches, epochs = _number(cfg, "minibatches"), _number(cfg, "epochs")
    detail = f"{_fmt(r, 'optimizer_steps', ',')} optimizer steps"
    if steps is not None and batches and epochs:
        detail = (f"**{steps // batches}/{epochs} full epochs** · "
                  f"{steps:,}/{batches * epochs:,} minibatches")
    if r.get("kl_stopped"):
        detail += " · **KL stop**"
    lr = f"LR {_fmt(r, 'lr', '.3e')}"
    if _number(r, "lr_scale") is not None:
        lr += f" (×{_fmt(r, 'lr_scale', '.3f')})"
    if _number(r, "next_lr") is not None:
        lr += f" → {_fmt(r, 'next_lr', '.3e')}"
        if _number(r, "next_lr_scale") is not None:
            lr += f" (×{_fmt(r, 'next_lr_scale', '.3f')})"
        lr += " next update"
    lines = [
        f"Update {r['iteration']:,} · {detail}",
        lr,
        f"KL {_fmt(r, 'policy_kl', '.6f')} · clipped {_fmt(r, 'policy_clip_fraction', '.1%')}",
        f"PPO surrogate {_fmt(r, 'surrogate', '+.6f')} · value loss {_fmt(r, 'value', '.6f')}",
        f"Velocity loss {_fmt(r, 'velocity_loss', '.6f')} · RMSE {_fmt(r, 'velocity_rmse')} m/s",
    ]
    if _number(r, "imitation_loss") is not None:
        lines.extend([
            f"**Weighted imitation loss** {_fmt(r, 'imitation_loss', '.6f')}",
            f"Raw imitation MSE · hip {_fmt(r, 'hip_imitation', '.6f')} · "
            f"knee {_fmt(r, 'knee_imitation', '.6f')} · roll {_fmt(r, 'roll_imitation', '.6f')}",
        ])
    lines.extend([
        f"{_fmt(r, 'steps_per_second', ',.0f')} steps/s · {_fmt(r, 'seconds', '.2f')} s/update "
        f"· {_fmt(r, 'rollout_seconds', '.2f')} s rollout",
        f"Torch peak reserved {_fmt(r, 'gpu_peak_mb', ',.0f')} MiB "
        f"· excluded transitions {_fmt(r, 'excluded_transitions', ',')}",
    ])
    return "\n\n".join(lines)


class MetricsPanel:
    def __init__(self, server, directory: Path):
        self.history = _History(directory)
        self.gui = server.gui
        self.last = None
        self.plots = {}
        self.results = self.gui.add_folder("Training · balance and gait", expand_by_default=False)
        with self.results:
            self.progress = self.gui.add_markdown("")
            self.summary = self.gui.add_markdown("Waiting for the first update")
        self.ppo = self.gui.add_folder("PPO · losses and performance", expand_by_default=False)
        with self.ppo:
            self.optimization = self.gui.add_markdown("Waiting for the first update")

    def _chart(self, title, series):
        keys = tuple(series)
        history = [r for r in self.history.rows if all(_number(r, k) is not None for k in keys)]
        if len(history) < 2:
            if title in self.plots:
                self.plots[title].visible = False
            return
        data = tuple(np.array([r[k] for r in history], dtype=np.float64) for k in ("iteration", *keys))
        if title in self.plots:
            self.plots[title].data = data
            self.plots[title].visible = True
            return
        axis = dict(stroke="#aab9c8", grid=dict(stroke="#38424f", width=1), ticks=dict(show=False))
        lines = tuple(dict(label=label, stroke=color, width=2, points=dict(show=False))
                      for label, color in zip(series.values(), ("#57d6ff", "#ffba6b")))
        self.plots[title] = self.gui.add_uplot(
            data, (dict(label="Iter"), *lines), title=title, height=116,
            scales={"x": {"time": False}},
            axes=(dict(axis, size=22, space=56), dict(axis, size=65, space=32)),
        )

    def update(self, frame):
        self.history.poll()
        cfg = self.history.cfg or {}
        current = int(frame["iteration"])
        target = _number(cfg, "iterations")
        following = f" · next {current + 1:,}" if not target or current < target else ""
        self.progress.content = (
            f"Update {current:,} / {_fmt(cfg, 'iterations', ',')}{following}  \n"
            f"{int(frame['total_steps']):,} world steps · last {_WINDOW} completed updates"
        )
        if not self.history.rows:
            if self.last is not None:
                self.last = None
                self.summary.content = self.optimization.content = "Waiting for the first update"
                for plot in self.plots.values():
                    plot.visible = False
            return
        if self.last is self.history.rows[-1]:
            return
        self.last = row = self.history.rows[-1]
        self.summary.content = _summary(row)
        self.optimization.content = _optimization(row, cfg)
        with self.results:
            self._chart("Forward speed · all worlds · m/s", {"forward_m_s": "Actual", "command_m_s": "Target"})
            self._chart("Mean reward per step", {"mean_reward": "Reward"})
            self._chart("Walk · alternating steps/s", {"walk_steps_s": "Cadence"})
            self._chart("Walk · control weights", {"walk_assist": "Reference", "walk_correction": "Policy scale"})
            self._chart("Walk · actual assistance", {"walk_minimal_assist": "Minimal", "walk_regular_assist": "Regular"})
            self._chart("Walk · forward speed · m/s", {
                "walk_minimal_forward_m_s": "Minimal", "walk_regular_forward_m_s": "Regular",
            })
            self._chart("Walk · rocking RMS · rad/s", {"walk_rock_rad_s": "Roll and pitch"})
            self._chart("Walk · mean positive speed excess · m/s", {"walk_overspeed_m_s": "Overspeed"})
        with self.ppo:
            self._chart("Policy KL", {"policy_kl": "KL"})
            self._chart("PPO surrogate loss", {"surrogate": "Loss"})
            self._chart("Weighted imitation loss", {"imitation_loss": "Loss"})
            self._chart("Velocity loss", {"velocity_loss": "Loss"})
