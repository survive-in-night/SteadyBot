"""Isolated full-update GPU probes; an OOM cannot kill the main trainer."""

from __future__ import annotations

import json
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from steadybot.training.adaptive_envs import (
    AdaptiveEnvironmentConfig, InsufficientGpuMemory,
    MemoryCalibration, calibration_from_probes, choose_environment_count,
    query_nvidia_memory_bytes,
)


PROBE_MARKER = "STEADYBOT_MEMORY_PROBE="


def _probe_fingerprint(config_path: Path, skill: str) -> str:
    from steadybot.entrypoints.paths import MODEL_XML
    digest = hashlib.sha256(skill.encode())
    for path in sorted(config_path.parent.glob("*.json")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(MODEL_XML.read_bytes())
    for source_name in ("tasks.py", "mjx_environment.py", "pools.py", "ppo.py", "memory_probe.py"):
        digest.update((Path(__file__).parent/source_name).read_bytes())
    for package in ("jax", "mujoco", "mujoco-mjx", "mujoco-warp", "flax", "optax"):
        try:
            digest.update(f"{package}={importlib.metadata.version(package)}".encode())
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        gpu = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ], text=True).splitlines()[0]
        digest.update(gpu.encode())
    except (OSError, subprocess.SubprocessError):
        pass
    return digest.hexdigest()


def _cache_path() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))
    return root/"steadybot"/"memory_probes.json"


def _read_cache() -> dict:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_cache(values: dict) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def run_probe_process(*, config_path: Path, skill: str, environments: int) -> int:
    _, free_before = query_nvidia_memory_bytes()
    minimum_free = free_before
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as output_file:
        process = subprocess.Popen([
            sys.executable, "-m", "steadybot.entrypoints.train",
            "--config", str(config_path), "--skill", skill,
            "--probe-envs", str(environments),
        ], text=True, stdout=output_file, stderr=subprocess.STDOUT)
        while process.poll() is None:
            try:
                _, current_free = query_nvidia_memory_bytes()
                minimum_free = min(minimum_free, current_free)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            time.sleep(0.2)
        output_file.seek(0)
        output = output_file.read()
    if process.returncode != 0:
        raise InsufficientGpuMemory(
            f"isolated probe for {environments} environments failed:\n{output[-2000:]}"
        )
    for line in reversed(output.splitlines()):
        if line.startswith(PROBE_MARKER):
            jax_peak = int(json.loads(line[len(PROBE_MARKER):])["peak_bytes"])
            external_peak = max(0, free_before-minimum_free)
            return max(jax_peak, external_peak)
    raise RuntimeError(f"memory probe returned no measurement:\n{output[-2000:]}")


def select_with_full_probe(*, config_path: Path, skill: str,
                           config: AdaptiveEnvironmentConfig) -> tuple[int, dict]:
    total, free = query_nvidia_memory_bytes()
    fingerprint = _probe_fingerprint(config_path, skill)
    cache = _read_cache()
    cached = cache.get(fingerprint)

    def finish(environments: int, report: dict) -> tuple[int, dict]:
        complete = {**report, "fingerprint": fingerprint,
                    "cached_previous": cached,
                    "free_bytes_at_start": free}
        cache[fingerprint] = {
            "environments": environments,
            "verified_peak_bytes": complete["verified_peak_bytes"],
            "free_bytes": free,
        }
        _write_cache(cache)
        return environments, complete

    reserve = max(int(total*config.headroom_fraction),
                  config.headroom_mib*1024*1024)
    if cached is not None:
        cached_envs = int(cached.get("environments", 0))
        cached_peak = int(cached.get("verified_peak_bytes", free+1))
        if (config.minimum_envs <= cached_envs <= config.maximum_envs and
                cached_peak+reserve <= free):
            try:
                reverified_peak = run_probe_process(
                    config_path=config_path, skill=skill,
                    environments=cached_envs)
                return finish(cached_envs, {
                    "total_bytes": total, "free_bytes": free,
                    "verified_peak_bytes": reverified_peak,
                    "selection_reason": "cache_full_update_reverified",
                })
            except InsufficientGpuMemory:
                pass
    first = max(config.minimum_envs, config.alignment)
    second = first+max(config.alignment, first)
    peak_a = run_probe_process(config_path=config_path, skill=skill,
                               environments=first)
    try:
        peak_b = run_probe_process(config_path=config_path, skill=skill,
                                   environments=second)
    except InsufficientGpuMemory:
        # A backend crash/illegal access is just as unsafe as OOM. Keep the
        # largest full-update probe that actually completed.
        verified_peak = run_probe_process(
            config_path=config_path, skill=skill, environments=first
        )
        return finish(first, {
            "total_bytes": total, "free_bytes": free,
            "probe_a": [first, peak_a], "probe_b": [second, "failed"],
            "verified_peak_bytes": verified_peak,
            "selection_reason": "larger_probe_failed",
        })
    probe_c = None
    if peak_b > peak_a:
        calibration = calibration_from_probes(
            envs_a=first, peak_a=peak_a, envs_b=second, peak_b=peak_b,
            workspace_bytes=max(peak_a//4, 128*1024*1024),
        )
    else:
        # Driver-level measurements are intentionally conservative but can be
        # noisy when compilation/fixed allocations dominate small batches.
        # Measure a wider baseline before estimating the per-world slope.
        expanded = min(config.maximum_envs, max(second*8, 256))
        peak_c = run_probe_process(
            config_path=config_path, skill=skill, environments=expanded)
        if peak_c > min(peak_a, peak_b):
            calibration = calibration_from_probes(
                envs_a=first, peak_a=min(peak_a, peak_b),
                envs_b=expanded, peak_b=peak_c,
                workspace_bytes=max(peak_a//4, 128*1024*1024),
            )
        else:
            # Last-resort conservative slope; the full candidate probe below
            # remains authoritative and can only reduce the result.
            per_world = max(1024*1024, peak_c//max(1, expanded))
            calibration = MemoryCalibration(
                fixed_bytes=max(0, peak_c-per_world*expanded),
                per_environment_bytes=per_world,
                compilation_workspace_bytes=max(peak_a//4, 128*1024*1024),
            )
    candidate = choose_environment_count(
        config=config, calibration=calibration,
        total_bytes=total, free_bytes=free,
    )
    # Verify the complete candidate. If an upper candidate fails, find the
    # highest aligned successful batch by bisection rather than accepting a
    # coarse geometric backoff.
    failed_candidates = []
    successful: tuple[int, int] | None = None
    failed_upper: int | None = None
    while candidate >= config.minimum_envs:
        try:
            verified_peak = run_probe_process(
                config_path=config_path, skill=skill, environments=candidate
            )
            successful = (candidate, verified_peak)
            if failed_upper is None or failed_upper-candidate <= config.alignment:
                return finish(candidate, {
                    "total_bytes": total, "free_bytes": free,
                    "probe_a": [first, peak_a], "probe_b": [second, peak_b],
                    "probe_c": probe_c, "failed_candidates": failed_candidates,
                    "verified_peak_bytes": verified_peak,
                    "fixed_bytes": calibration.fixed_bytes,
                    "per_environment_bytes": calibration.per_environment_bytes,
                    "selection_reason": "highest_aligned_full_update",
                })
            next_candidate = ((candidate+failed_upper)//2//config.alignment)*config.alignment
            if next_candidate <= candidate:
                return finish(candidate, {
                    "total_bytes": total, "free_bytes": free,
                    "probe_a": [first, peak_a], "probe_b": [second, peak_b],
                    "probe_c": probe_c, "failed_candidates": failed_candidates,
                    "verified_peak_bytes": verified_peak,
                    "fixed_bytes": calibration.fixed_bytes,
                    "per_environment_bytes": calibration.per_environment_bytes,
                    "selection_reason": "highest_aligned_full_update",
                })
            candidate = next_candidate
        except InsufficientGpuMemory:
            failed_candidates.append(candidate)
            failed_upper = candidate
            if successful is None:
                candidate = (int(candidate*0.8)//config.alignment)*config.alignment
            else:
                candidate = (((successful[0]+failed_upper)//2)//config.alignment)*config.alignment
    raise InsufficientGpuMemory("no environment count passed the isolated full-update probe")
