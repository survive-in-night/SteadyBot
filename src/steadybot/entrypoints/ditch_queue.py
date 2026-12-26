"""Follow one live Jump Mix queue through OOM retries, then run Ditch and MOPD."""
import argparse
import json
import os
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
    mopd, updates = stage("mopd")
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
    os.environ["STEADYBOT_TEACHER_MIX"] = str(source.resolve())
    os.environ["STEADYBOT_TEACHER_DITCH"] = str(ditch.resolve())
    final = queue.train(folder, "mopd", "mopd_training.json", updates, ditch)
    queue.check_checkpoint(final / f"model_{mopd + updates - 1}.pt", mopd + updates - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path, nargs="?")
    parser.add_argument("pid", type=int, nargs="?")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--mix-teacher", type=Path)
    parser.add_argument("--wait-free-mib", type=int, default=0)
    args = parser.parse_args()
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
