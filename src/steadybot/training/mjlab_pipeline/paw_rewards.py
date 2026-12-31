"""Per-robot PPO rewards from sampled rollout frames, independent of the optimizer."""
from collections import deque

import numpy as np


_GROUPS = {
    "Balance": ("Upright", "Height", "Yaw rate", "Support", "Stand drift", "Body rocking", "Fall"),
    "Motion": ("Velocity", "Overspeed", "Clearance", "Slip", "Step", "Course", "Cross-track", "Line drift"),
    "Motors": ("Effort", "Action change", "Oscillation"),
}
_LABELS = (*_GROUPS, "Total")


def _values(frame):
    # The trainer includes every physics outcome in totals, even between
    # published snapshots. Summing the visible samples would lose those steps.
    names = frame["reward_names"]
    groups = np.array([np.isin(names, group) for group in _GROUPS.values()])
    parts = np.stack((frame["terms"], frame["totals"]), axis=1)
    total = np.stack((frame["reward"], frame["score"]), axis=1)
    return np.concatenate((parts @ groups.T, total[..., None]), axis=2)


def _chart(gui, title):
    axis = dict(stroke="#aab9c8", grid=dict(stroke="#38424f", width=1), ticks=dict(show=False))
    colors = ("#57d6ff", "#ffba6b", "#ed91ba", "#73e8b3")
    lines = tuple(dict(label=label, stroke=color, width=2, points=dict(show=False))
                  for label, color in zip(_LABELS, colors, strict=True))
    return gui.add_uplot(
        tuple(np.empty(0) for _ in range(len(lines) + 1)), (dict(label="s"), *lines),
        title=title, height=116, visible=False, scales={"x": {"time": False}},
        axes=(dict(axis, size=22, space=56), dict(axis, size=65, space=32)),
    )


class RewardPanel:
    """Keep one current episode for each world, including the unselected ones."""

    def __init__(self, gui):
        self.history = {}
        self.summary = gui.add_markdown("Waiting for PPO rewards")
        self.charts = (_chart(gui, "Reward per step · sampled"), _chart(gui, "Episode reward · cumulative"))

    def update(self, frame, index):
        values = _values(frame)
        for i, world in enumerate(frame["env_ids"]):
            if world not in self.history:
                # The default 10 s episode has at most 500 control steps.
                self.history[world] = deque(maxlen=512)
            rows = self.history[world]
            episode, age = int(frame["episode"][i]), float(frame["age"][i])
            if rows and (rows[-1][0] != episode or age < rows[-1][1]):
                rows.clear()
            # Optimizer snapshots and selection changes can repeat a step.
            if age > 0 and (not rows or rows[-1][1] < age):
                rows.append((episode, age, values[i]))

        selected = frame["env_ids"][index]
        rows = self.history[selected]
        lines = [f"**Env {selected} · episode {frame['episode'][index]}**", ""]
        if rows:
            lines.extend(("| PPO reward | Step | Episode |", "|---|---:|---:|"))
            for name, (step, total) in zip(_LABELS, values[index].T, strict=True):
                lines.append(f"| {name} | {step:+.5f} | {total:+.3f} |")
        else:
            lines.append("Waiting for the first step")
        self.summary.content = "\n".join(lines)
        if len(rows) < 2:
            for chart in self.charts:
                chart.visible = False
            return
        times = np.array([row[1] for row in rows])
        series = np.array([row[2] for row in rows], dtype=np.float64).T
        for i, chart in enumerate(self.charts):
            chart.data = (times, *series[:, i].copy())
            chart.visible = True
