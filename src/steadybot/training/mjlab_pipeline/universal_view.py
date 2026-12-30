"""Sampled attention and physical channels for the selected Viser world."""

import numpy as np


HEADS = ("Mean", "Head 1", "Head 2", "Head 3", "Head 4")
TOKENS = ("IMU", "UL", "UR", "LL", "LR", "Wh", "Roll", "Cmd")
NAMES = ("Body IMU", "Left upper leg", "Right upper leg", "Left lower leg",
         "Right lower leg", "Wheels", "Hip roll", "Radar + XYZ")
LEGEND = "IMU body · UL/UR thighs · LL/LR shins<br>Wh wheels · Roll hips · Cmd radar + XYZ"


def entropy_bits(weights):
    """Shannon entropy of each displayed distribution, including sparse masks."""
    p = np.asarray(weights, dtype=np.float64)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def _spatial(label, rows, tokens=TOKENS, names=NAMES):
    # Fixed breakpoints preserve comparability across heads and training steps.
    colors = ("#20385a", "#24548c", "#227298", "#b8dcdf", "#ffd782", "#ffae50", "#ff7853")
    bins = np.searchsorted([.05, .09, .12, .13, .16, .25], rows)
    bits = entropy_bits(rows)
    out = [
        f'<b>{label}</b><br>Mean row entropy {bits.mean():.3f} / 3 bits<br>',
        '<svg width="100%" viewBox="0 0 300 236" style="display:block;font:11px sans-serif" '
        'text-anchor="middle" fill="currentColor">',
    ]
    for i, token in enumerate(tokens):
        out.append(f'<text x="{45+34*i}" y="14">{token}</text>'
                   f'<text x="13" y="{37+27*i}">{token}</text>')
    for i, row in enumerate(rows):
        for j, weight in enumerate(row):
            x, y = 29 + 34*j, 20 + 27*i
            color = colors[bins[i, j]]
            ink = "#fff" if bins[i, j] < 3 else "#101c2e"
            out.append(
                f'<g><title>{names[i]} reads {names[j]} · {weight:.2%} · row {abs(bits[i]):.3f} bits</title>'
                f'<rect x="{x}" y="{y}" width="32" height="25" rx="3" fill="{color}"/>'
                f'<text x="{x+16}" y="{y+17}" fill="{ink}">{weight:.0%}</text></g>'
            )
    return "".join(out) + "</svg>"


def _time(label, weights, stride, summaries):
    count = len(weights) - (4 if summaries else 0)
    width = 300 / len(weights)
    # Use one visible ceiling per strip, labelled explicitly for comparison.
    ceiling = min(1., max(.1, np.ceil(weights.max() * 10) / 10))
    out = [
        f'<div>{label} · {abs(entropy_bits(weights)):.2f} bits · scale {ceiling:.0%}</div>',
        '<svg width="100%" viewBox="0 0 300 58" style="display:block">',
    ]
    for i, weight in enumerate(weights):
        memory = i >= count
        source = f"Memory {i-count+1}" if memory else f"{i*stride} steps ago"
        color = "#d77a27" if memory else "#1987b3"
        height = 35 * weight / ceiling
        out.append(f'<g><title>{source} · {weight:.2%}</title>'
                   f'<rect x="{i*width:.1f}" width="{width-2:.1f}" height="37" fill="#8499ae" opacity=".17"/>'
                   f'<rect x="{i*width:.1f}" y="{37-height:.2f}" width="{width-2:.1f}" '
                   f'height="{height:.2f}" fill="{color}"/>'
                   f'<text x="{(i+.5)*width-1:.1f}" y="49" text-anchor="middle" '
                   f'font-size="10" fill="currentColor">{weight*100:.0f}</text></g>')
    return "".join(out) + "</svg>"


POOL_GROUPS = ("All tokens", *NAMES)


def pooling_panel(frame, index, source, names=NAMES):
    if "pool_weights" not in frame:
        return ""
    weights = frame["pool_weights"][index]
    age = int(frame["pool_age"][index])
    values = weights.mean(0) if source == 0 else weights[source - 1]
    out = [
        f"<hr><b>Learned Attention Pooling · {names[source-1] if source else POOL_GROUPS[0]}</b><br>",
        f"History {age / 50:.2f} s · shared across heads<br>",
        "Recent → older · 100% per interval<br>",
        "Dashed line = uniform · hover for details<br>",
    ]
    for i, (start, end) in enumerate(((0, 32), (32, 128), (128, 256), (256, 512)), 1):
        out.append(f"<br><b>M{i} · {start/50:.2f}–{end/50:.2f} s</b> ")
        if age < end:
            out.append(f"· collecting {max(0, age-start)}/{end-start}<br>")
            continue
        row = values[start:end].astype(np.float64)
        if not np.isfinite(row).all() or row.sum() <= 0:
            out.append("· unavailable<br>")
            continue
        peak = int(row.argmax())
        # Equal-duration bins within each strip. Entropy and peak use raw steps.
        bins = row.reshape(32, -1)
        mass = bins.sum(1)
        scale = max(2 / len(bins), mass.max())
        out.append(f"· {entropy_bits(row):.2f}/{np.log2(len(row)):.2f} bits<br>")
        if np.ptp(row) < 1e-8:
            out.append(f"Uniform · {row[0]:.3%} per step")
        else:
            out.append(f"Peak {row[peak]:.3%} · {(start+peak+1)/50:.2f} s ago")
        out.append(f' · {bins.shape[1]*20} ms/bar<svg width="100%" viewBox="0 0 320 44">')
        for k, total in enumerate(mass):
            first = start + k * bins.shape[1] + 1
            last = first + bins.shape[1] - 1
            height = 40 * total / scale
            color = "#d97706" if total >= 1/32 else "#1687ac"
            title = f"{first/50:.2f}–{last/50:.2f} s ago · {total:.3%}"
            out.append(f'<rect x="{k*10}" y="{42-height:.2f}" width="9" height="{height:.2f}" fill="{color}"><title>{title}</title></rect>')
        y = 42 - 40 / (32 * scale)
        out.append(f'<path d="M0 {y:.2f} H320" stroke="currentColor" stroke-dasharray="3 3" pointer-events="none"/></svg>')
    return "".join(out)


def attention_panel(frame, index, head=0, source=0, *, tokens=TOKENS, names=NAMES, legend=LEGEND):
    """Head zero selects the mean. Older recordings only contain this mean."""
    maps = frame["spatial"][index]
    temporal = frame["temporal"][index]
    local = temporal[0, :17]
    if maps.ndim == 4:
        maps = maps[:, head-1] if head else maps.mean(axis=1)
        if head:
            local = frame["local_heads"][index, head-1]
    elif head:
        return "Only mean attention was recorded."
    if not np.isfinite(maps).all() or not maps.sum():
        return "Waiting for attention weights…"
    out = [
        f'<b>Env {int(frame["env_ids"][index])} · {HEADS[head]}</b><br>',
        'Rows read columns. Hover for exact weights.<br>',
        f'{legend}<br>',
        '<span style="color:#227298">■ Low</span> · '
        '<span style="background:#b8dcdf;color:#101c2e"> 12.5% uniform </span> · '
        '<span style="color:#e46829">■ High</span><br>',
        '0 bits = one source · 3 bits = uniform<hr>',
        _spatial("Spatial · pass 1", maps[0], tokens, names),
        _spatial("Spatial · shared pass 3", maps[1], tokens, names),
        '<hr><b>Time · token average (%)</b><br>Now → past · orange = learned memory<br>0–0.64 · 0.64–2.56 · 2.56–5.12 · 5.12–10.24 s<br>',
        _time("Shared pass 2 · 1-step", local, 1, False),
        'Pass 4 · separate scales<br>',
    ]
    for k, (size, stride) in enumerate(((13, 1), (21, 1), (21, 4), (21, 8)), 1):
        if not head or k == head:
            out.append(_time(f"H{k} · {size-5} × {stride} steps", temporal[k, :size], stride, True))
    return "".join(out) + pooling_panel(frame, index, source, names)


def dashboard(frame, i, front_only_updates=0):
    updates, windows, ppo, value, velocity, imitation, lr, memory = frame[
        "universal_stats"
    ]
    stage = (
        f"Balance · {int(windows)}/3"
        if updates < 0
        else f"Mixed · update {int(updates)}"
    )
    h = frame["hardware"][i]
    policy, rollout = frame.get("stand_eval", (-1, -1))
    scores = " · ".join(
        name + (f" {rate:.1%}" if rate >= 0 else " pending")
        for name, rate in (("Stand eval", policy), ("PPO rollout", rollout))
    )
    if "jump_mix" in frame:
        stage = f"Jump mix · update {int(updates)}"
        scores = "Flat and mountain starts · ReachPoint + FollowPoint"
    if "reach_flat" in frame or "reach_terrain" in frame:
        surface = "mountains" if "reach_terrain" in frame and not frame.get("flat_reach", [0])[0] else "flat"
        stage = f"ReachPoint · {surface} · update {int(updates)}"
        scores = "Stationary target · hold for 2 seconds"
        if "reach_course" in frame:
            n, total, low, high, angle, mastery, rate = frame["reach_course"]
            stage = f"ReachPoint · {surface} · {int(n)}/{int(total)} · update {int(updates)}"
            if front_only_updates and frame["iteration"][0] < front_only_updates:
                angle = min(90, angle)
            held = f"{rate:.1%}" if rate >= 0 else "pending"
            scores = (f"New starts {low:g}–{high:g} m · ±{angle:g}° · "
                      f"Approach EMA {mastery:.1%} · 2 s hold {held}")
    if "stand_warmup" in frame and frame["stand_warmup"][0]:
        stage = "Stand · flat"
        scores = "Balance · Z = 0.2"
    if "jump_follow" in frame:
        stage = f"Jump + FollowPoint · update {int(updates)}"
        scores = "Stand gate disabled"
    lines = [
        f"<h4>Universal C · {stage}</h4>",
        scores + "<br>",
        "Stand only · unlock after 3 policy checks at ≥85%<br>"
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
    return "".join(lines)
