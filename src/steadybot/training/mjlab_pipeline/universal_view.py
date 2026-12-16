"""Sampled attention and physical channels for the selected Viser world."""

import numpy as np


def heat(rows):
    # Fixed scale, one cell per source. Never stretch tiny numerical fluctuations.
    return "".join(
        "".join(
            f'<span title="{value:.3f}" style="color:rgb(40,{int(60 + 175 * min(1, value**0.5))},220)">■</span>'
            for value in row
        )
        + "<br>"
        for row in rows
    )


def dashboard(frame, i):
    updates, windows, ppo, value, velocity, imitation, lr, memory = frame[
        "universal_stats"
    ]
    stage = (
        f"Balance · {int(windows)}/3"
        if updates < 0
        else f"Mixed · update {int(updates)}"
    )
    h = frame["hardware"][i]
    lines = [
        f"<h4>Universal C · {stage}</h4>",
        "Stand only · other tasks locked until 3 windows at ≥85%<br>"
        if updates < 0
        else "",
        f"LR {lr:.3g} · reserved {memory:.2f} GiB<br>",
        f"PPO {ppo:.5f} · value {value:.4f}<br>Velocity {velocity:.4f} · imitation {imitation:.4f}",
        "<h4>IMU · m/s² | rad/s</h4>",
    ]
    for name, start in zip(
        ("Body", "Upper L", "Upper R", "Lower L", "Lower R"), (0, 6, 15, 24, 33)
    ):
        lines.append(
            f"{name} {np.round(h[start : start + 3], 2)} | {np.round(h[start + 3 : start + 6], 2)}<br>"
        )
    lines.append(
        f"Radar {np.round(h[54:56], 2)} m/s · {h[56]:.0%}<h4>Encoder · rad | rad/s | previous command</h4>"
    )
    for name, start in zip(
        (
            "Hip L",
            "Hip R",
            "Knee L",
            "Knee R",
            "Wheel L",
            "Wheel R",
            "Roll L",
            "Roll R",
        ),
        (12, 21, 30, 39, 42, 45, 48, 51),
    ):
        lines.append(
            f"{name} {h[start]:+.3f} | {h[start + 1]:+.2f} | {h[start + 2]:+.3f}<br>"
        )
    lines.append(
        "<h4>Attention · 1 → 2 → 2 → 3</h4>Body · UL · UR · LL · LR · Wheels · Roll · Radar<br>"
    )
    for label, rows in zip(
        ("Spatial · pass 1", "Spatial · shared pass 3"), frame["spatial"][i]
    ):
        lines.append(label + "<br>" + heat(rows))
    lines.append("Time · shared pass 2, then four scales in pass 4<br>")
    for row, size in zip(frame["temporal"][i], (17, 13, 21, 21, 21)):
        lines.append(heat([row[:size]]))
    return "".join(lines)
