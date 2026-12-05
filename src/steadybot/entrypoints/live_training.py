"""Attach a CPU-only viewer to a running SteadyBot training session."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def _experiment_name(task_id: str) -> str:
    from steadybot.training.mjlab_pipeline.registry import task_definition

    return task_definition(task_id).experiment_name


def _resolve_session(task_id: str, run: str) -> Path:
    root = Path("logs") / "rsl_rl" / _experiment_name(task_id)
    if run == "latest":
        candidates = sorted(
            root.glob("*/live/session.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"no live sessions found below {root.resolve()}; start steadybot-train first"
            )
        return candidates[0]
    candidate = root / run / "live" / "session.json"
    if not candidate.exists():
        raise FileNotFoundError(f"live session does not exist: {candidate.resolve()}")
    return candidate


def main() -> None:
    if os.name == "nt":
        try:
            import psutil

            process = psutil.Process()
            process.nice(psutil.IDLE_PRIORITY_CLASS)
            logical_cpus = psutil.cpu_count(logical=True) or 1
            if logical_cpus > 2:
                process.cpu_affinity([logical_cpus - 1])
        except (ImportError, psutil.Error, ValueError):
            pass
    parser = argparse.ArgumentParser(
        description="View exact shared-memory snapshots from a real training batch"
    )
    parser.add_argument("task_id", nargs="?")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--session", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("viser", "native"), default="viser")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES", ""):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.session is None and args.task_id is None:
        parser.error("TASK_ID is required unless --session is provided")
    session_path = (
        args.session.resolve()
        if args.session is not None
        else _resolve_session(args.task_id, args.run).resolve()
    )
    from steadybot.training.mjlab_pipeline.live_viewer import (
        LiveSnapshotReader,
        ViserLiveViewer,
        run_native,
    )

    reader = LiveSnapshotReader(session_path)
    try:
        if args.backend == "native":
            run_native(reader)
        else:
            ViserLiveViewer(reader, open_browser=args.open_browser).run()
    finally:
        reader.close()


if __name__ == "__main__":
    main()
