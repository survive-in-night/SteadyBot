"""Launcher and live control loop. Run from repository root with python -m studio."""

import argparse
import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

from .engine import DEFAULT, ROOT, TASK, World, catalog
from .robot import DEFAULT as DEFAULT_ROBOT
from .robot import Profile, available, duplicate
from .scene import Scene
from .takes import CAMERAS, SIZES, Take, export, script_vector, screen_vector

OUTPUT = ROOT / "recordings"
SCRIPTS = ROOT / "studio/scenarios"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="Drive the robot with WASD in a dedicated live window")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--robot", default=DEFAULT_ROBOT, help="Profile under studio/robots")
    p.add_argument("--task", help="Override automatic MJLab task selection")
    p.add_argument(
        "--terrain", action="store_true", help="Keep terrain from the model scenario"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--script", type=Path)
    p.add_argument("--duration", type=float)
    p.add_argument("--size", choices=SIZES, default="1080p")
    p.add_argument("--camera", choices=["recorded", *CAMERAS], default="recorded")
    p.add_argument("--hide", nargs="*", choices=["arrow", "trail", "speed"], default=[])
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--replay", type=Path)
    p.add_argument(
        "--batch", action="store_true", help="Record the entire script without a window"
    )
    p.add_argument(
        "--record", action="store_true", help="Start live recording immediately"
    )
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    if args.demo:
        if args.script or args.replay or args.batch:
            p.error("--demo requires manual control, without --script, --batch or --replay")
        if args.camera == "recorded":
            args.camera = "top"
    return args


def launcher(args):
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    root = tk.Tk()
    root.title("SteadyBot Studio")
    root.resizable(False, False)
    box = ttk.Frame(root, padding=22)
    box.grid()
    ttk.Label(box, text="SteadyBot Studio", font=("Segoe UI", 20, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w"
    )
    choices = catalog()
    selected = next(
        (name for name, path in choices.items() if path == args.checkpoint),
        str(args.checkpoint),
    )
    model = tk.StringVar(value=selected)
    ttk.Label(box, text="Чекпойнт").grid(row=1, column=0, sticky="w")
    ttk.Combobox(box, textvariable=model, values=list(choices), width=62).grid(
        row=1, column=1, pady=12
    )

    def browse():
        path = filedialog.askopenfilename(
            initialdir=ROOT / "logs", filetypes=[("PPO", "*.pt")]
        )
        if path:
            model.set(path)

    ttk.Button(box, text="Обзор…", command=browse).grid(row=1, column=2, padx=6)

    def option(row, label, items):
        value = tk.StringVar(value=items[0])
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
        ttk.Combobox(box, textvariable=value, values=items, state="readonly").grid(
            row=row, column=1, sticky="w", pady=4
        )
        return value

    script = option(
        2,
        "Сценарий",
        ["Ручное управление"] + [p.name for p in sorted(SCRIPTS.glob("*.py"))],
    )
    location = option(3, "Площадка", ["Ангар", "Рельеф из модели"])
    size = option(4, "Видео", list(SIZES))
    camera = option(5, "Камера", ["Авто", *CAMERAS])
    versions = sorted(available(), key=lambda name: name != DEFAULT_ROBOT)
    robot = tk.StringVar(value=versions[0] if versions else "—")
    ttk.Label(box, text="Версия робота").grid(row=6, column=0, sticky="w")
    selector = ttk.Combobox(box, textvariable=robot, values=versions, state="readonly")
    selector.grid(row=6, column=1, sticky="w", pady=4)

    def clone():
        name = simpledialog.askstring(
            "Новая версия", f"Имя копии {robot.get()}", parent=root
        )
        if not name:
            return
        try:
            folder = duplicate(robot.get(), name)
            selector.configure(values=available())
            robot.set(name)
            if sys.platform == "win32":
                import os

                os.startfile(folder)
            else:
                messagebox.showinfo("Новая версия", str(folder))
        except (ValueError, OSError) as exc:
            messagebox.showerror("Новая версия", str(exc))

    ttk.Button(box, text="Создать копию", command=clone).grid(row=6, column=2)
    ttk.Label(
        box,
        text="WASD или ЛКМ — направление    •    ПКМ — камера    •    R — запись\n1–4 — ракурсы    •    Пробел — пауза    •    Esc — закончить",
        justify="left",
    ).grid(row=7, columnspan=3, sticky="w", pady=15)

    def start(mode):
        args.camera = "recorded" if camera.get() == "Авто" else camera.get()
        args.size = size.get()
        if mode == "replay":
            path = filedialog.askopenfilename(
                initialdir=OUTPUT, filetypes=[("Запись", "frames.npz")]
            )
            if not path:
                return
            args.replay = Path(path).parent
        else:
            args.robot = robot.get()
            try:
                profile = Profile(args.robot)
                profile.resolve(profile.validate())
            except Exception as exc:
                return messagebox.showerror("Версия робота", str(exc))
            args.checkpoint = choices.get(model.get(), Path(model.get()))
            if not args.checkpoint.is_file():
                return messagebox.showerror("Модель", "Выберите файл .pt")
            for config in ("scenario.json", "training.json"):
                if not args.checkpoint.with_name(config).is_file():
                    return messagebox.showerror(
                        "Модель", f"Рядом с чекпойнтом отсутствует {config}."
                    )
            args.script = (
                SCRIPTS / script.get() if script.get().endswith(".py") else None
            )
            if mode == "batch" and not args.script:
                return messagebox.showinfo(
                    "Сценарий", "Выберите сценарий .py для автоматической записи."
                )
            args.batch = mode == "batch"
            args.terrain = location.get() != "Ангар"
        root.destroy()

    ttk.Button(box, text="Открыть сцену", command=lambda: start("live")).grid(
        row=8, column=0, sticky="w"
    )
    ttk.Button(box, text="Записать сценарий", command=lambda: start("batch")).grid(
        row=8, column=1, sticky="w"
    )
    ttk.Button(box, text="Переснять…", command=lambda: start("replay")).grid(
        row=8, column=2
    )
    root.protocol("WM_DELETE_WINDOW", lambda: sys.exit(0))
    root.mainloop()


def demo_overlay(pg, screen, font, keys, power, paused):
    panel = pg.Surface((screen.get_width(), 48), pg.SRCALPHA)
    panel.fill((12, 21, 33, 225))
    for i, key in enumerate("WASD"):
        active = keys[ord(key.lower())] and not paused
        x = 12 + i * 36
        pg.draw.rect(panel, (61, 220, 202) if active else (55, 70, 88),
                     (x, 8, 31, 32), border_radius=5)
        glyph = font.render(key, True, (10, 23, 30) if active else "white")
        panel.blit(glyph, glyph.get_rect(center=(x + 15, 24)))
    label = "Paused  |  Space to resume" if paused else f"Drive  {power:.0%}   - / +"
    panel.blit(font.render(label, True, "white"), (166, 16))
    if screen.get_width() > 800:
        panel.blit(font.render("1-4 camera     Space pause     Esc exit", True, "white"), (screen.get_width()-335, 16))
    screen.blit(panel, (0, screen.get_height()-48))


def live(args, world, script, limit, flags):
    import pygame as pg

    pg.display.init()
    size = (450, 800) if args.size == "shorts" else (1120, 630)
    screen = pg.display.set_mode(size)
    if args.demo:
        pg.font.init()
        font = pg.font.Font(None, 22)
    scene = Scene(world.model, size, world.robot)
    clock = pg.time.Clock()
    view = list(CAMERAS.get(args.camera, CAMERAS["orbit"]))
    auto = args.camera == "recorded"
    paused = False
    power = 0.85
    take = Take() if args.record else None
    tick = 0
    jobs = []

    def finish(record):
        if record and record.rows:
            folder = record.save(world, args)
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "studio",
                        "--replay",
                        str(folder),
                        "--size",
                        args.size,
                    ],
                    cwd=ROOT,
                )
            )

    try:
        while tick < limit:
            clock.tick(round(1 / world.dt))
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    return
                if args.demo and event.type == pg.WINDOWFOCUSLOST:
                    paused = True
                if event.type == pg.KEYDOWN:
                    k = event.key
                    if k == pg.K_ESCAPE:
                        return
                    if k == pg.K_SPACE:
                        paused = not paused
                    if k == pg.K_r:
                        if take is None:
                            take = Take()
                        else:
                            previous, take = take, None
                            finish(previous)
                    if pg.K_1 <= k <= pg.K_4:
                        view = list(CAMERAS[list(CAMERAS)[k - pg.K_1]])
                        auto = False
                    if k in (pg.K_v, pg.K_t, pg.K_h):
                        j = (pg.K_v, pg.K_t, pg.K_h).index(k)
                        flags[j] = not flags[j]
                    if k in (pg.K_EQUALS, pg.K_MINUS, pg.K_KP_PLUS, pg.K_KP_MINUS):
                        power = np.clip(
                            power
                            + (0.05 if k in (pg.K_EQUALS, pg.K_KP_PLUS) else -0.05),
                            0,
                            1,
                        )
                if event.type == pg.MOUSEMOTION and event.buttons[2]:
                    auto = False
                    view[0] -= event.rel[0] * 0.007
                    view[1] = np.clip(view[1] + event.rel[1] * 0.007, 0.1, 1.565)
                if event.type == pg.MOUSEWHEEL:
                    auto = False
                    view[2] = np.clip(view[2] * 0.9**event.y, 0.82, 13)
            t = tick * world.dt
            status = "PAUSED" if paused else ("REC" if take is not None else "LIVE")
            control = (
                "view only"
                if not world.steer
                else ("script" if script else f"input {power:.2f}")
            )
            pg.display.set_caption(
                f"SteadyBot Studio   |   {status}   {t:.2f} s   |   {control}   |   R record   Space pause   Esc exit"
            )
            if paused:
                if args.demo:
                    demo_overlay(pg, screen, font, pg.key.get_pressed(), power, True)
                    pg.display.flip()
                continue
            if auto and "camera" in script:
                view = list(script["camera"](t))
            keys = pg.key.get_pressed()
            if getattr(world, "jump", False):
                if keys[pg.K_UP] or keys[pg.K_DOWN]:
                    world.z = round(float(np.clip(world.z+.02*(keys[pg.K_UP]-keys[pg.K_DOWN]),0,1)),2)
                if keys[pg.K_HOME]:
                    world.z = .2
                pg.display.set_caption(f"Jump MIT | WASD drive | Up/Down Z {world.z:.2f} | Home neutral | Space pause")
            if script:
                cmd = script_vector(script, t)
            elif not args.demo and pg.mouse.get_pressed()[0]:
                x, y = pg.mouse.get_pos()
                cmd = power * screen_vector(
                    (x - size[0] / 2) / 160, (size[1] / 2 - y) / 160, view[0]
                )
            else:
                cmd = power * screen_vector(
                    keys[pg.K_d] - keys[pg.K_a], keys[pg.K_w] - keys[pg.K_s], view[0]
                )
            if not world.steer:
                cmd = np.zeros(2)
            state = world.step(cmd)
            if take is not None:
                take.add(state, cmd, view, flags)
            image = scene.frame(state, cmd, view, tick, flags)
            screen.blit(pg.image.fromstring(image.tobytes(), size, "RGB"), (0, 0))
            if args.demo:
                demo_overlay(pg, screen, font, keys, power, False)
            pg.display.flip()
            tick += 1
            if state[-1]:
                scene.reset()
    finally:
        pg.display.quit()
        finish(take)
        for job in jobs:
            if job.wait():
                print("Export failed. Use --replay to retry.", file=sys.stderr)


def main():
    args = arguments()
    if len(sys.argv) == 1:
        launcher(args)
    args.output = args.output.resolve()
    flags = [n not in args.hide for n in ("arrow", "trail", "speed")]
    if args.replay:
        export(
            args.replay,
            SIZES[args.size],
            args.camera,
            [i for i, f in enumerate(flags) if not f],
            camera_fn=runpy.run_path(str(args.script))["camera"]
            if args.script
            else None,
        )
        return
    script = runpy.run_path(str(args.script)) if args.script else {}
    if args.batch and not script:
        raise ValueError("--batch requires --script")
    duration = (
        args.duration if args.duration is not None else script.get("DURATION", math.inf)
    )
    if duration <= 0 or (args.batch and not math.isfinite(duration)):
        raise ValueError("Specify positive DURATION or --duration")
    family = json.loads(
        args.checkpoint.with_name("scenario.json").read_text(encoding="utf-8-sig")
    )["family"]
    task = args.task or {"stand": "Mjlab-Stand-Flat-SteadyBot", "drive": TASK}.get(
        family
    )
    if not task:
        raise ValueError(f"Unknown policy family {family!r}. Specify --task.")
    args.task = task
    print("Opening", args.checkpoint, flush=True)
    world = World(args.checkpoint, task, args.seed, args.terrain, args.robot)
    try:
        if (script or args.demo) and not world.steer:
            raise ValueError(
                "This policy has no travel_direction_xyz. Use manual preview or choose a direction model."
            )
        limit = (
            max(1, round(duration / world.dt)) if math.isfinite(duration) else math.inf
        )
        if not args.batch:
            live(args, world, script, limit, flags)
            return
        take = Take()
        for i in range(limit):
            t = i * world.dt
            cmd = script_vector(script, t)
            camera = (
                script.get("camera", lambda t: CAMERAS["orbit"])(t)
                if args.camera == "recorded"
                else CAMERAS[args.camera]
            )
            state = world.step(cmd)
            take.add(state, cmd, camera, flags)
            if i % 50 == 0:
                print(f"Simulating {t:.2f} s", flush=True)
        folder = take.save(world, args)
    finally:
        world.close()
    export(folder, SIZES[args.size])


if __name__ == "__main__":
    main()
