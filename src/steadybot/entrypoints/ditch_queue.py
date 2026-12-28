"""Follow one live Jump Mix queue through OOM retries, then run Ditch and MOPD."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import time

import psutil

from . import universal_queue as queue


def stage(name):
    u = json.loads((queue.ROOT / f"{name}.json").read_text())["jump"]["universal"]
    return u["lr_start_step"], u["lr_steps"]


def wait_for_gpu(required):
    from steadybot.training.mjlab_pipeline.adaptive import _gpu_memory_mib
    while True:
        total, free = _gpu_memory_mib()
        if required > total:
            raise ValueError("Requested free memory exceeds GPU capacity")
        if free >= required:
            return
        print(f"Waiting for GPU: {free}/{required} MiB available", flush=True)
        time.sleep(15)


def follow(folder, pid):
    supervisor = psutil.Process(pid)
    if "steadybot.entrypoints.universal_queue" not in supervisor.cmdline():
        raise ValueError("Expected the Jump Mix supervisor")
    print(f"Waiting for {pid} in {folder}", flush=True)
    status = supervisor.wait()
    if status not in (0, None):
        raise RuntimeError(f"Jump Mix exited with status {status}")
    log = max(folder.glob("jump_mix*.log"), key=lambda path: path.stat().st_mtime_ns)
    marker = "[INFO] Logging experiment in directory: "
    with log.open(encoding="utf-8", errors="replace") as stream:
        run = Path(next(line.partition(marker)[2].strip() for line in stream if marker in line))
    return run / f"model_{stage('ditch')[0] - 1}.pt"


def continue_training(source, folder, resume=None):
    start, count = stage("ditch")
    mopd, _ = stage("mopd")
    if start + count != mopd:
        raise ValueError("Ditch and MOPD budgets must be contiguous")
    queue.check_checkpoint(source, start - 1)
    checkpoint = source
    if resume is not None:
        step = int(resume.stem.removeprefix("model_"))
        if not start <= step < mopd - 1:
            raise ValueError("Expected an unfinished Ditch checkpoint")
        queue.check_checkpoint(resume, step)
        checkpoint = resume
        count = mopd - step - 1
    queue.release_viewer(checkpoint.parent)
    run = queue.train(folder, "ditch", "ditch_training.json", count, checkpoint)
    ditch = run / f"model_{mopd - 1}.pt"
    queue.check_checkpoint(ditch, mopd - 1)
    queue.release_viewer(run)
    distill(source, ditch, folder)


def prepare_student(source, ditch, folder):
    env = dict(os.environ, PYTHONUTF8="1", STEADYBOT_TRANSFORMER_CACHE="graph",
               STEADYBOT_PHYSICS_PROFILE="optimized", OMP_NUM_THREADS="2")
    prefix = [sys.executable, "-u", "-m"]
    for domain, teacher in (("ditch", ditch), ("mix", source), ("recovery", source)):
        with (folder / f"{domain}_expert.log").open("w") as out:
            subprocess.run([*prefix, "steadybot.training.mjlab_pipeline.demonstrations",
                            domain, str(teacher), str(folder)], env=env, check=True,
                           stdout=out, stderr=subprocess.STDOUT)
    subprocess.run([*prefix, "steadybot.training.mjlab_pipeline.sequence_bc", str(source),
                    str(folder)], env=env, check=True)


def joint_training(source, ditch, folder, resume=None):
    """Keep the original Jump Mix student and train both domains throughout."""
    start, count = stage("joint")
    student = resume or source
    step = int(student.stem.removeprefix("model_"))
    end = start + count - 1
    if not start - 1 <= step < end or student.resolve() == ditch.resolve():
        raise ValueError("Expected Jump Mix or an unfinished joint run")
    if resume and step >= start:
        scenario = json.loads((resume.parent / "scenario.json").read_text())
        if not scenario["jump"]["universal"].get("mopd", {}).get("joint_ppo"):
            raise ValueError("Resume must come from joint training")
    if not all((folder / f"{domain}.pt").is_file() for domain in ("mix", "ditch")):
        raise ValueError("Missing expert demonstrations")
    queue.check_checkpoint(student, step)
    os.environ["STEADYBOT_BC_DATA"] = str(folder.resolve())
    os.environ["STEADYBOT_TEACHER_MIX"] = str(source.resolve())
    os.environ["STEADYBOT_TEACHER_DITCH"] = str(ditch.resolve())
    output = Path(tempfile.mkdtemp(prefix="joint_", dir=folder))
    print(f"Joint training logs: {output}", flush=True)
    final = queue.train(output, "joint", "joint_training.json", end - step, student)
    queue.check_checkpoint(final / f"model_{end}.pt", end)


def distill(source, ditch, folder, *, prepared=False, resume=None):
    mopd, updates = stage("mopd")
    if not prepared and resume is None:
        prepare_student(source, ditch, folder)
    student = resume or folder / f"model_{mopd - 1}.pt"
    step = int(student.stem.removeprefix("model_"))
    end = mopd + updates - 1
    if resume is not None and not mopd <= step < end:
        raise ValueError("Expected an unfinished MOPD checkpoint")
    if student.resolve() in (source.resolve(), ditch.resolve()):
        raise ValueError("Keep the student in a separate directory from the teachers")
    if not all((folder / f"{domain}.pt").is_file() for domain in ("mix", "ditch")):
        raise ValueError("Missing BC demonstrations")
    queue.check_checkpoint(student, step)
    # train --resume only accepts a direct child run of the experiment root.
    experiment = source.resolve().parent.parent
    if student.resolve().parent.parent != experiment:
        run = Path(tempfile.mkdtemp(prefix="bc_student_", dir=experiment))
        shutil.copyfile(folder / "training.json", run / "training.json")
        student = Path(shutil.copyfile(student, run / student.name))
    os.environ["STEADYBOT_BC_DATA"] = str(folder.resolve())
    os.environ["STEADYBOT_TEACHER_MIX"] = str(source.resolve())
    os.environ["STEADYBOT_TEACHER_DITCH"] = str(ditch.resolve())
    output = Path(tempfile.mkdtemp(prefix="resume_", dir=folder)) if resume else folder
    print(f"MOPD logs: {output}", flush=True)
    final = queue.train(output, "mopd", "mopd_training.json", end - step, student)
    queue.check_checkpoint(final / f"model_{end}.pt", end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path, nargs="?")
    parser.add_argument("pid", type=int, nargs="?")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-mopd", type=Path, help="Resume a numbered MOPD checkpoint with --prepared demos")
    parser.add_argument("--joint", action="store_true", help="Joint PPO directly from Jump Mix with --prepared demos")
    parser.add_argument("--mix-teacher", type=Path)
    parser.add_argument("--ditch-teacher", type=Path)
    parser.add_argument("--prepared", type=Path, help="Reuse a finished BC directory")
    parser.add_argument("--wait-free-mib", type=int, default=0)
    args = parser.parse_args()
    if args.joint:
        if not (args.mix_teacher and args.ditch_teacher and args.prepared) or args.resume_mopd or args.queue or args.pid:
            parser.error("--joint needs both teachers and --prepared, optionally --resume")
        queue.check_checkpoint(args.mix_teacher, stage("joint")[0] - 1)
        queue.check_checkpoint(args.ditch_teacher, stage("mopd")[0] - 1)
        joint_training(args.mix_teacher, args.ditch_teacher, args.prepared, args.resume)
        sys.exit(0)
    if args.resume_mopd and not args.prepared:
        parser.error("--resume-mopd requires --prepared")
    if args.prepared and not args.ditch_teacher:
        parser.error("--prepared requires both teacher paths")
    if args.ditch_teacher:
        if not args.mix_teacher or args.resume or args.queue or args.pid:
            parser.error("Pass both teachers without a running queue or resume")
        queue.check_checkpoint(args.mix_teacher, stage("ditch")[0] - 1)
        queue.check_checkpoint(args.ditch_teacher, stage("mopd")[0] - 1)
        folder = args.prepared or Path(tempfile.mkdtemp(prefix="two_stage_", dir="logs"))
        print(f"Output: {folder}", flush=True)
        distill(args.mix_teacher, args.ditch_teacher, folder, prepared=bool(args.prepared),
                resume=args.resume_mopd)
        sys.exit(0)
    if args.resume is not None:
        if not args.mix_teacher or args.queue or args.pid:
            parser.error("--resume requires --mix-teacher and no running queue")
    elif not args.queue or not args.pid or args.mix_teacher:
        parser.error("Provide the live Jump Mix queue and PID")
    folder = Path(tempfile.mkdtemp(prefix="ditch_queue_", dir="logs"))
    print(f"Output: {folder}", flush=True)
    teacher = args.mix_teacher or follow(args.queue, args.pid)
    if args.wait_free_mib:
        wait_for_gpu(args.wait_free_mib)
    continue_training(teacher, folder, args.resume)
