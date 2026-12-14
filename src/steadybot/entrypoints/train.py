"""SteadyBot MJLab/rsl_rl training entry point with adaptive native-world probes."""

from __future__ import annotations

import argparse
import atexit
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile


def _windows_process_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 5  # access denied
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(handle)


def _acquire_task_lock(task_id: str) -> Path:
    root = Path("artifacts") / "training-locks"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{task_id}.json"
    if path.exists():
        try:
            owner = json.loads(path.read_text(encoding="utf-8"))
            owner_pid = int(owner["pid"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            owner_pid = -1
        if owner_pid > 0 and _windows_process_alive(owner_pid):
            raise RuntimeError(
                f"training for {task_id} is already running (PID {owner_pid}); "
                "use steadybot-live to reconnect instead of starting a duplicate"
            )
        path.unlink(missing_ok=True)
    descriptor = json.dumps({"task_id": task_id, "pid": os.getpid()})
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"training lock appeared concurrently: {path}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(descriptor)

    def release() -> None:
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
            if int(current.get("pid", -1)) == os.getpid():
                path.unlink(missing_ok=True)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    atexit.register(release)
    return path


def _default_overlay(task_id: str) -> Path:
    family = task_id.split("-")[1]
    if family == "FollowPoint":
        return Path(__file__).resolve().parents[3] / "modes/follow_point/training.json"
    name = {"Stand": "stand", "Drive": "drive", "FollowPoint": "drive", "JumpLand": "jump_land", "GetUp": "get_up"}[family]
    return Path("config") / "training" / "mjlab" / f"{name}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mit-mode", action="store_true",
                        help="Use joint position control for legs and torque control for wheels")
    parser.add_argument("--experiment", help="separate log directory and training lock for a parallel experiment")
    parser.add_argument(
        "--scenario-config", type=Path,
        default=Path(os.environ["STEADYBOT_SCENARIO_CONFIG"]) if os.environ.get("STEADYBOT_SCENARIO_CONFIG") else None,
        help="validated JSON scene/scenario program",
    )
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument(
        "--resume", nargs="?", const="latest", metavar="CHECKPOINT",
        help="resume full PPO state from latest or an explicit .pt checkpoint",
    )
    parser.add_argument(
        "--initialize-actor", type=Path, metavar="CHECKPOINT",
        help="warm-start actor/normalizer only; reset critic, optimizer, iteration and action std",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-live-view", action="store_true",
                        help="disable live snapshots of the actual training batch")
    parser.add_argument("--live-viewer", choices=("viser", "native"))
    parser.add_argument("--live-sample-envs", type=int)
    parser.add_argument("--live-fps", type=int)
    parser.add_argument("--no-open-browser", action="store_true")
    parser.add_argument("--_probe-envs", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.experiment and not (args.experiment.isascii() and args.experiment.isidentifier()):
        parser.error("--experiment must be an ASCII identifier")

    if os.name != "nt":
        parser.error("SteadyBot GPU training is supported only on native Windows")
    # MJLab 1.3's generic launcher forces EGL.  SteadyBot calls run_train directly
    # and lets native MuJoCo use its Windows GLFW/default backend.
    os.environ.pop("MUJOCO_GL", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")

    if args._probe_envs is None:
        try:
            _acquire_task_lock(f"{args.task_id}_{args.experiment}" if args.experiment else args.task_id)
        except RuntimeError as exc:
            parser.error(str(exc))

    import torch

    if not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable. Run scripts\\setup-mjlab-windows.cmd and "
            "verify the NVIDIA driver; CPU fallback is disabled."
        )

    import mjlab.tasks
    from mjlab.scripts.train import TrainConfig, run_train
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    if args.task_id not in list_tasks() or not args.task_id.endswith("-SteadyBot"):
        parser.error(f"unknown SteadyBot task {args.task_id!r}; run steadybot-list-envs")
    config_path = (args.config or _default_overlay(args.task_id)).resolve()
    env_cfg = load_env_cfg(args.task_id)
    agent_cfg = load_rl_cfg(args.task_id)
    if args.experiment:
        agent_cfg.experiment_name += "_" + args.experiment
    # New runs use skill courses. Older checkpoints retain their original DSL.
    default_course = args.scenario_config is None and args.resume is None
    if default_course:
        args.scenario_config = Path(__file__).resolve().parents[3] / "config/scenarios/courses" / _default_overlay(args.task_id).name
        if args.task_id.split("-")[1] == "FollowPoint":
            args.scenario_config = _default_overlay(args.task_id).with_name("scenario.json")
        if args.task_id.split("-")[1] == "Stand":
            args.scenario_config = args.scenario_config.with_name("stand_recovery.json")
    elif args.resume is not None:
        from .play_mjlab import _latest_checkpoint
        previous = _latest_checkpoint(agent_cfg.experiment_name) if args.resume == "latest" else Path(args.resume)
        snapshot = previous.parent / "scenario.json"
        if snapshot.exists() and args.scenario_config is None:
            args.scenario_config = snapshot
        if args.config is None and (previous.parent / "training.json").exists():
            config_path = previous.parent / "training.json"
    overlay = load_overlay(config_path, mit_mode=args.mit_mode)
    mit = bool(overlay.get("actuator", {}).get("mit_mode"))
    scenario_program = None
    if args.scenario_config is not None:
        scenario_program = load_scenario_program(args.scenario_config)
        task_family = {
            "FollowPoint": "drive", "Stand": "stand", "Drive": "drive",
            "JumpLand": "jump_land", "GetUp": "get_up",
        }[args.task_id.split("-")[1]]
        if scenario_program.document["family"] != task_family:
            parser.error(
                f"scenario family {scenario_program.document['family']!r} does not match task {task_family!r}"
            )
        if default_course:
            from steadybot.training.mjlab_pipeline.registry import task_definition
            ids = task_definition(args.task_id).scenarios
            scenario_program = scenario_program.select(tuple(name for name in scenario_program.scenario_names
                if any(name == base or name.startswith(base + "_") for base in ids)))
        if args._probe_envs is not None and os.getenv("STEADYBOT_PROBE_SCENARIOS"):
            scenario_program = scenario_program.select(tuple(json.loads(os.environ["STEADYBOT_PROBE_SCENARIOS"])))
        os.environ["STEADYBOT_PROBE_SCENARIOS"] = json.dumps(scenario_program.scenario_names)
        apply_scenario_program(env_cfg, scenario_program)
        os.environ["STEADYBOT_SCENARIO_CONFIG"] = str(args.scenario_config.resolve())
    adaptive = apply_overlay(env_cfg, agent_cfg, overlay)
    ppo_overlay = overlay.get("ppo", {})
    os.environ["STEADYBOT_LR_DECAY"] = json.dumps(
        [ppo_overlay["learning_rate"], ppo_overlay["lr_half_life_iterations"], ppo_overlay["minimum_learning_rate"]]
        if "lr_half_life_iterations" in ppo_overlay else None
    )
    os.environ["STEADYBOT_ACTION_STD_MIN"] = str(ppo_overlay.get("minimum_action_std", 0.05))
    os.environ["STEADYBOT_ACTION_STD_MAX"] = str(ppo_overlay.get("maximum_action_std", 1.0))
    os.environ["STEADYBOT_INITIAL_ACTION_STD"] = str(
        agent_cfg.actor.distribution_cfg.get("init_std", 1.0)
    )
    if args.max_iterations is not None:
        if args.max_iterations <= 0:
            parser.error("--max-iterations must be positive")
        agent_cfg.max_iterations = args.max_iterations

    if args._probe_envs is not None:
        # ``run_train`` selects CPU when CUDA_VISIBLE_DEVICES is absent.  The
        # isolated adaptive probe must exercise the real GPU backend and its
        # actual Warp/Torch memory footprint.
        os.environ["STEADYBOT_LIVE_VIEW"] = "0"
        env_cfg.scene.num_envs = args._probe_envs
        agent_cfg.max_iterations = 1
        agent_cfg.save_interval = 1000000
        agent_cfg.logger = "tensorboard"
        agent_cfg.upload_model = False
        with tempfile.TemporaryDirectory(prefix="steadybot_mjlab_probe_") as directory:
            run_train(args.task_id, TrainConfig(env=env_cfg, agent=agent_cfg), Path(directory))
        print("STEADYBOT_MJLAB_PROBE_OK=" + json.dumps({"num_envs": args._probe_envs}))
        return

    if args.num_envs is not None:
        if args.num_envs <= 0:
            parser.error("--num-envs must be positive")
        adaptive = replace(adaptive, enabled=False, num_envs=args.num_envs)

    if args.dry_run:
        selected = adaptive.num_envs if not adaptive.enabled else adaptive.minimum_envs
        report = {"mode": "dry-run", "adaptive": adaptive.enabled}
    else:
        from steadybot.training.mjlab_pipeline.adaptive import preflight_fixed, select_environment_count
        # The isolated probe and its cache must see exactly the resolved MIT profile.
        with tempfile.TemporaryDirectory(prefix="steadybot_config_") as folder:
            probe_path = config_path
            if mit:
                probe_path = Path(folder) / "training.json"
                probe_path.write_text(json.dumps(overlay), encoding="utf-8")
            if adaptive.enabled:
                selected, report = select_environment_count(args.task_id, probe_path, adaptive)
            else:
                selected = adaptive.num_envs
                report = preflight_fixed(args.task_id, probe_path, selected, adaptive)
    env_cfg.scene.num_envs = selected
    live = {
        "enabled": True,
        "backend": "viser",
        "sample_envs": 16,
        "fps": 10,
        "auto_open": True,
        **overlay.get("live_view", {}),
    }
    if args.no_open_browser:
        live["auto_open"] = False
    if args.no_live_view:
        live["enabled"] = False
    if args.live_viewer is not None:
        live["backend"] = args.live_viewer
    if args.live_sample_envs is not None:
        live["sample_envs"] = args.live_sample_envs
    if args.live_fps is not None:
        live["fps"] = args.live_fps
    if not 1 <= int(live["sample_envs"]) <= 32:
        parser.error("--live-sample-envs must be in 1..32")
    if not 1 <= int(live["fps"]) <= 60:
        parser.error("--live-fps must be in 1..60")
    os.environ["STEADYBOT_LIVE_VIEW"] = "1" if live["enabled"] else "0"
    os.environ["STEADYBOT_LIVE_BACKEND"] = str(live["backend"])
    os.environ["STEADYBOT_LIVE_SAMPLE_ENVS"] = str(live["sample_envs"])
    os.environ["STEADYBOT_LIVE_FPS"] = str(live["fps"])
    os.environ["STEADYBOT_LIVE_AUTO_OPEN"] = "1" if live["auto_open"] else "0"
    os.environ["STEADYBOT_LIVE_TASK_ID"] = args.task_id
    print(json.dumps({
        "task_id": args.task_id,
        "num_envs": selected,
        "independent_warp_worlds": selected,
        "adaptive_report": report,
        "config": str(config_path),
        "control_mode": "mit_mode" if mit else "torque",
        "scenario_config": str(args.scenario_config.resolve()) if args.scenario_config else "built-in JSON DSL",
        "scenario_hash": scenario_program.digest if scenario_program else env_cfg.commands["motion"].scenario_program and "built-in",
        "live_view": live,
    }, indent=2))
    if args.dry_run or args.preflight_only:
        return
    log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    if args.resume is not None and args.initialize_actor is not None:
        parser.error("--resume and --initialize-actor are mutually exclusive")
    if args.initialize_actor is not None:
        initialize_path = args.initialize_actor.resolve()
        if not initialize_path.is_file():
            parser.error(f"checkpoint not found: {initialize_path}")
        payload = torch.load(initialize_path, map_location="cpu", weights_only=False)
        infos = payload.get("infos") or {}
        from steadybot.domain.motion import DEFAULT_MORPHOLOGY
        if infos.get("morphology_hash") != DEFAULT_MORPHOLOGY.schema_hash:
            parser.error("actor checkpoint morphology is incompatible")
        os.environ["STEADYBOT_INITIALIZE_ACTOR"] = str(initialize_path)
        print(f"[WARM START] Actor and observation normalizer only: {initialize_path}")
    else:
        os.environ.pop("STEADYBOT_INITIALIZE_ACTOR", None)
    if args.resume is not None:
        if args.resume == "latest":
            candidates = sorted(
                (path for path in log_root.glob("*/latest.pt") if path.is_file()),
                key=lambda path: path.stat().st_mtime,
            )
            if not candidates:
                parser.error(f"no resumable latest.pt below {log_root.resolve()}")
            resume_path = candidates[-1].resolve()
        else:
            resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            parser.error(f"checkpoint not found: {resume_path}")
        try:
            relative = resume_path.relative_to(log_root.resolve())
        except ValueError:
            parser.error(f"resume checkpoint must be below {log_root.resolve()}")
        if len(relative.parts) != 2:
            parser.error("resume checkpoint must be directly inside one run directory")
        import torch
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        infos = payload.get("infos") or {}
        from steadybot.domain.motion import DEFAULT_MORPHOLOGY
        if infos.get("morphology_hash") != DEFAULT_MORPHOLOGY.schema_hash:
            parser.error(
                "checkpoint uses the old morphology and cannot resume after common hip-roll; "
                "it remains legacy experimental"
            )
        agent_cfg.resume = True
        agent_cfg.load_run = relative.parts[0]
        agent_cfg.load_checkpoint = relative.parts[1]
        print(f"[RESUME] Full actor/critic/optimizer/normalizer/RNG state: {resume_path}")
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_name += f"_{agent_cfg.run_name}"
    if scenario_program is not None:
        snapshot = scenario_program.to_runtime_dict()
        for scenario in snapshot["scenarios"]:
            for obj in scenario["topology"]:
                if obj["type"] == "mjcf_asset":
                    obj["asset"] = str((scenario_program.source.parent / obj["asset"]).resolve())
        destination = log_root / run_name / "scenario.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        if mit or "group_weights" in snapshot or overlay.get("observations", {}).get("actor_architecture") == "spatial_stand_transformer":
            destination.with_name("training.json").write_text(json.dumps(overlay, indent=2), encoding="utf-8")
        if args.task_id.split("-")[1] == "FollowPoint":
            import hashlib
            source = args.initialize_actor or (resume_path if args.resume is not None else None)
            provenance = {"seed": agent_cfg.seed, "scenario": scenario_program.digest,
                          "source": str(source.resolve()) if source else None,
                          "sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source else None}
            destination.with_name("provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    run_train(
        args.task_id,
        TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=[0]),
        log_root / run_name,
    )


if __name__ == "__main__":
    main()
