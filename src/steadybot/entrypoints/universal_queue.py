"""Run whole-map ReachPoint from scratch, then resume its final model in Jump Mix."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import psutil


ROOT = Path("modes/universal_c")
PORT = 8082


def stages():
    def settings(name):
        return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))["jump"][
            "universal"
        ]

    reach, mix = settings("reach_terrain"), settings("jump_mix")
    if mix["lr_start_step"] != reach["lr_steps"]:
        raise ValueError("Jump Mix must start immediately after ReachPoint")
    return reach["lr_steps"], mix["lr_steps"]


def train(folder, profile, config, count, checkpoint=None):
    args = [
        sys.executable,
        "-u",
        "-m",
        "steadybot.entrypoints.train",
        "Mjlab-FollowPoint-Flat-SteadyBot",
        "--experiment",
        "universal_c",
        "--config",
        str(ROOT / config),
        "--scenario-config",
        str(ROOT / f"{profile}.json"),
        "--num-envs",
        "16384",
        "--max-iterations",
        str(count),
        "--live-fps",
        "15",
        "--live-sample-envs",
        "16",
        "--live-viewer",
        "viser",
        "--no-open-browser",
    ]
    if checkpoint is not None:
        args.extend(["--resume", str(checkpoint)])
    env = os.environ.copy()
    env.pop("STEADYBOT_INITIALIZE_ACTOR", None)
    env.update(
        STEADYBOT_LIVE_PORT=str(PORT),
        STEADYBOT_PHYSICS_PROFILE="optimized",
        STEADYBOT_TRANSFORMER_CACHE="graph",
        STEADYBOT_UC_FUSED="1",
        STEADYBOT_UC_ST="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    log = folder / f"{profile}.log"
    print(f"{profile} · {count} updates · {log}", flush=True)
    with log.open("w", encoding="utf-8") as out:
        subprocess.run(args, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    marker = "[INFO] Logging experiment in directory: "
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if marker in line:
                return Path(line.partition(marker)[2].strip())
    raise RuntimeError(f"No training directory in {log}")


def check_checkpoint(path, iteration):
    # Keep torch and its allocations out of the parent during the next stage.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
keys = ("actor_state_dict", "critic_state_dict", "optimizer_state_dict")
if state["iter"] != int(sys.argv[2]) or not all(state.get(key) for key in keys):
    raise ValueError("Incomplete checkpoint or unexpected iteration")
""",
            str(path),
            str(iteration),
        ],
        check=True,
    )


def release_viewer(run):
    live = run / "live"
    meta = live / "viewer.json"
    if meta.exists():
        try:
            viewer = psutil.Process(json.loads(meta.read_text(encoding="utf-8"))["pid"])
            args = viewer.cmdline()
            if (
                "steadybot.entrypoints.live_training" in args
                and str((live / "session.json").resolve()) in args
            ):
                viewer.terminate()
                viewer.wait(30)
        except psutil.NoSuchProcess:
            pass
    for _ in range(30):
        with socket.socket() as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", PORT)) != 0:
                return
        time.sleep(1)
    raise RuntimeError(f"Port {PORT} is still occupied")


def main(source=None):
    reach, mix = stages()
    Path("logs").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="universal_queue_", dir="logs"))
    remaining = reach
    if source is not None:
        step = int(source.stem.removeprefix("model_"))
        if reach <= step < reach + mix - 1:
            check_checkpoint(source, step)
            final = train(folder, "jump_mix", "jump_mix_training.json", reach + mix - step - 1, source)
            check_checkpoint(final / f"model_{reach + mix - 1}.pt", reach + mix - 1)
            return
        if not 0 <= step < reach - 1:
            raise ValueError("Expected an unfinished ReachPoint checkpoint")
        check_checkpoint(source, step)
        remaining -= step + 1
    run = train(folder, "reach_terrain", "terrain_training.json", remaining, source)
    checkpoint = run / f"model_{reach - 1}.pt"
    check_checkpoint(checkpoint, reach - 1)
    release_viewer(run)
    final = train(folder, "jump_mix", "jump_mix_training.json", mix, checkpoint)
    check_checkpoint(final / f"model_{reach + mix - 1}.pt", reach + mix - 1)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    main(parser.parse_args().resume)
