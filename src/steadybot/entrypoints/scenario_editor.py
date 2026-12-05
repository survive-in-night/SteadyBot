"""Desktop editor for the same JSON program consumed by training and evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from steadybot.training.mjlab_pipeline.scenario_dsl import compile_scene_spec, load_scenario_program


def save_course(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(source, encoding="utf-8")
        compile_scene_spec(load_scenario_program(temp)).compile()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def edit_course(path: Path, family: str) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
    from tkinter.scrolledtext import ScrolledText

    path = path.resolve()
    root = tk.Tk()
    root.title(f"STEADYBOT scenario editor · {path.name}")
    bar = ttk.Frame(root)
    bar.pack(fill="x")
    editor = ScrolledText(root, width=96, height=34, undo=True)
    editor.pack(fill="both", expand=True)
    templates = Path(__file__).resolve().parents[3] / "config/scenarios/courses"
    initial = path if path.exists() else templates / f"{family}.json"
    editor.insert("1.0", initial.read_text(encoding="utf-8"))
    notice = tk.StringVar(value=str(path))
    ttk.Label(root, textvariable=notice).pack(anchor="w")

    def save():
        try:
            save_course(path, editor.get("1.0", "end-1c"))
        except (ValueError, OSError) as exc:
            messagebox.showerror("Scenario validation", str(exc))
            return False
        notice.set(f"Saved · {path}")
        return True

    def insert(kind):
        try:
            doc = json.loads(editor.get("1.0", "end-1c"))
            names = [s["id"] for s in doc["scenarios"]]
            scenario_id = simpledialog.askstring("Scenario", ", ".join(names), initialvalue=names[0])
            if scenario_id is None:
                return
            sc = doc["scenarios"][names.index(scenario_id)]
            xyz = simpledialog.askstring(kind, "World-local X, Y, Z (metres)", initialvalue="1, 0, 0.15")
            if xyz is None:
                return
            position = [float(v) for v in xyz.split(",")]
            if len(position) != 3:
                raise ValueError("Enter three coordinates")
            if kind == "Spawn":
                sc.setdefault("spawn", {})["position"] = position
            elif kind == "Obstacle":
                sc["topology"].append(dict(id=f"obstacle_{len(sc['topology'])}", type="box",
                                           position=position, size=[0.1, 0.2, 0.05]))
            else:
                phase = dict(id=f"checkpoint_{len(sc['phases'])}", command=[0.3, 0, 0],
                             until=dict(operator="zone", center=position, size=[0.4, 0.4, 0.8]), timeout_s=10)
                if kind == "Finish":
                    phase.update(command=[0, 0, 0], hold_s=1)
                    phase["until"] = dict(operator="all", conditions=[phase["until"], dict(operator="speed", max=0.05)])
                    sc["phases"].append(phase)
                    sc["success"] = dict(operator="course_complete")
                else:
                    sc["phases"].insert(max(0, len(sc["phases"])-1), phase)
            editor.delete("1.0", "end")
            editor.insert("1.0", json.dumps(doc, ensure_ascii=False, indent=2))
        except (ValueError, KeyError, IndexError) as exc:
            messagebox.showerror(kind, str(exc))

    def trial():
        if not save():
            return
        checkpoint = filedialog.askopenfilename(title="Policy checkpoint", filetypes=[("Checkpoint","*.pt")])
        if not checkpoint:
            return
        overlay = filedialog.askopenfilename(title="Training overlay for this checkpoint", filetypes=[("JSON","*.json")])
        if not overlay:
            return
        seed = simpledialog.askinteger("Trial", "Evaluation seed", initialvalue=43)
        if seed is None:
            return
        family = load_scenario_program(path).document["family"]
        task = {"drive":"Drive", "stand":"Stand", "get_up":"GetUp", "jump_land":"JumpLand"}[family]
        report = path.with_suffix(f".seed-{seed}.report.json")
        log = report.with_suffix(".log")
        with log.open("w", encoding="utf-8") as output:
            proc = subprocess.Popen([sys.executable, "-m", "steadybot.entrypoints.eval_mjlab",
                                     f"Mjlab-{task}-Flat-SteadyBot", "--scenario-config", str(path),
                                     "--checkpoint", checkpoint, "--config", overlay, "--seed", str(seed),
                                     "--num-envs", "1", "--output", str(report)], stdout=output,
                                    stderr=subprocess.STDOUT)
        notice.set(f"Trial PID {proc.pid} · {log}")
        def finish():
            if proc.poll() is None:
                root.after(1000, finish)
            else:
                notice.set(str(report) if proc.returncode == 0 else f"Trial failed · {log}")
        root.after(1000, finish)

    for kind in ("Spawn", "Obstacle", "Checkpoint", "Finish"):
        ttk.Button(bar, text=kind, command=lambda k=kind: insert(k)).pack(side="left")
    ttk.Button(bar, text="Validate and save", command=save).pack(side="left")
    ttk.Button(bar, text="Run seeded trial", command=trial).pack(side="left")
    root.mainloop()
