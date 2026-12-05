"""OOM-safe isolated full-update probes for native MJLab worlds."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .config_overlay import AdaptiveConfig


def _gpu_memory_mib() -> tuple[int, int]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    total, free = (int(value.strip()) for value in result.stdout.splitlines()[0].split(","))
    return total, free


def _aligned(value: int, alignment: int) -> int:
    return value // alignment * alignment


def _probe(*, task_id: str, config_path: Path, environments: int, reserve_mib: int) -> tuple[bool, int, str]:
    command = [sys.executable, "-m", "steadybot.entrypoints.train", task_id,
               "--config", str(config_path), "--_probe-envs", str(environments)]
    if scenario := os.getenv("STEADYBOT_SCENARIO_CONFIG"):
        command.extend(["--scenario-config", scenario])
    minimum_free = 1 << 60
    crossed_reserve = False
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output:
        process = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "0",
                "PYTHONUNBUFFERED": "1",
            },
        )
        while process.poll() is None:
            try:
                _, free = _gpu_memory_mib()
                minimum_free = min(minimum_free, free)
                if free < reserve_mib:
                    crossed_reserve = True
                    process.terminate()
                    break
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            time.sleep(0.2)
        try:
            return_code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait()
        output.seek(0)
        captured = output.read()
    overflow_markers = ("contact overflow", "nconmax exceeded", "njmax exceeded")
    overflow = any(marker in captured.lower() for marker in overflow_markers)
    success = return_code == 0 and not crossed_reserve and not overflow
    reason = "ok" if success else (
        "VRAM reserve crossed" if crossed_reserve else
        "contact/constraint capacity overflow" if overflow else captured[-2000:]
    )
    return success, minimum_free if minimum_free < (1 << 60) else -1, reason


def select_environment_count(task_id: str, config_path: Path, config: AdaptiveConfig) -> tuple[int, dict[str, object]]:
    total, free = _gpu_memory_mib()
    reserve = max(int(total * config.headroom_fraction), config.headroom_mib)
    gpu_identity = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    source_root = Path(__file__).parent
    template_hash = hashlib.sha256(
        b"".join(path.read_bytes() for path in sorted(source_root.glob("*.py")))
    ).hexdigest()
    versions = {}
    for package in ("mjlab", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    fingerprint = hashlib.sha256(json.dumps({
        "task": task_id,
        "config": config_path.read_text(encoding="utf-8"),
        "adaptive": asdict(config),
        "gpu": gpu_identity,
        "template_hash": template_hash,
        "versions": versions,
        "scenario_config": (
            Path(os.environ["STEADYBOT_SCENARIO_CONFIG"]).read_text(encoding="utf-8")
            if os.environ.get("STEADYBOT_SCENARIO_CONFIG") else "built-in"
        ),
    }, sort_keys=True).encode()).hexdigest()
    cache_path = Path("artifacts") / "adaptive" / f"{fingerprint}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        candidate = int(cached["num_envs"])
        print(f"[PREFLIGHT] Revalidating cached num_envs={candidate} ...", flush=True)
        started = time.monotonic()
        ok, min_free, _ = _probe(task_id=task_id, config_path=config_path,
                                 environments=candidate, reserve_mib=reserve)
        print(
            f"[PREFLIGHT] cached candidate {'passed' if ok else 'failed'} in "
            f"{time.monotonic() - started:.1f}s; minimum free VRAM={min_free} MiB",
            flush=True,
        )
        if ok:
            cached.update({"cache_revalidated": True, "minimum_free_mib": min_free})
            return candidate, cached

    minimum = max(config.alignment, _aligned(config.minimum_envs, config.alignment))
    maximum = _aligned(config.maximum_envs, config.alignment)
    probes: list[dict[str, object]] = []
    reason = "not probed"

    def measured_probe(candidate: int) -> tuple[bool, int, str]:
        print(
            f"[PREFLIGHT] Full Warp rollout + PPO update: num_envs={candidate} ...",
            flush=True,
        )
        started = time.monotonic()
        ok, min_free, reason = _probe(task_id=task_id, config_path=config_path,
                                      environments=candidate, reserve_mib=reserve)
        probes.append({"num_envs": candidate, "ok": ok, "minimum_free_mib": min_free})
        print(
            f"[PREFLIGHT] num_envs={candidate} {'passed' if ok else 'failed'} in "
            f"{time.monotonic() - started:.1f}s; minimum free VRAM={min_free} MiB",
            flush=True,
        )
        return ok, min_free, reason

    ok_min, free_min, reason = measured_probe(minimum)
    if not ok_min:
        raise RuntimeError(f"minimum {minimum} environments failed full PPO probe: {reason}")

    # Two measured points estimate fixed and per-world memory.  This avoids a
    # long 16,32,64,... doubling sequence before the user sees training.
    sample = min(maximum, max(minimum, _aligned(minimum * 4, config.alignment)))
    low = minimum
    if sample > minimum:
        ok_sample, free_sample, reason = measured_probe(sample)
        if ok_sample:
            low = sample
            used_min = max(0, free - free_min)
            used_sample = max(0, free - free_sample)
            per_world_mib = max(
                (used_sample - used_min) / max(1, sample - minimum), 0.25
            )
            fixed_mib = max(0.0, used_min - per_world_mib * minimum)
            capacity = int(max(0.0, free - reserve - fixed_mib) / per_world_mib * 0.9)
            candidate = max(low, min(maximum, _aligned(capacity, config.alignment)))
        else:
            candidate = _aligned((minimum + sample) // 2, config.alignment)
    else:
        candidate = minimum

    high = maximum + config.alignment
    if candidate > low:
        ok, _, reason = measured_probe(candidate)
        if ok:
            low = candidate
        else:
            high = candidate
            candidate = _aligned((minimum + candidate) // 2, config.alignment)
            while candidate > low:
                ok, _, reason = measured_probe(candidate)
                if ok:
                    low = candidate
                    break
                high = candidate
                candidate = _aligned((low + high) // 2, config.alignment)

    while high - low > config.alignment:
        candidate = _aligned((low + high) // 2, config.alignment)
        if candidate <= low:
            break
        ok, _, _ = measured_probe(candidate)
        if ok:
            low = candidate
        else:
            high = candidate
    report = {"num_envs": low, "gpu_total_mib": total,
              "gpu_free_at_start_mib": free, "reserve_mib": reserve,
              "probes": probes, "cache_revalidated": False}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return low, report


def preflight_fixed(task_id: str, config_path: Path, environments: int, config: AdaptiveConfig) -> dict[str, object]:
    total, free = _gpu_memory_mib()
    reserve = max(int(total * config.headroom_fraction), config.headroom_mib)
    print(f"[PREFLIGHT] Fixed num_envs={environments}: full Warp/PPO update ...", flush=True)
    started = time.monotonic()
    ok, minimum_free, reason = _probe(task_id=task_id, config_path=config_path,
                                      environments=environments, reserve_mib=reserve)
    print(
        f"[PREFLIGHT] fixed candidate {'passed' if ok else 'failed'} in "
        f"{time.monotonic() - started:.1f}s; minimum free VRAM={minimum_free} MiB",
        flush=True,
    )
    if not ok:
        raise RuntimeError(f"fixed num_envs={environments} failed full PPO preflight: {reason}")
    return {"num_envs": environments, "gpu_total_mib": total,
            "gpu_free_at_start_mib": free, "reserve_mib": reserve,
            "minimum_free_mib": minimum_free, "mode": "fixed"}
