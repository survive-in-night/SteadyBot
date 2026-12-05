"""Conservative environment-count selection and GPU memory preflight."""

from __future__ import annotations

from dataclasses import dataclass
import math
import subprocess


class InsufficientGpuMemory(RuntimeError):
    pass


@dataclass(frozen=True)
class AdaptiveEnvironmentConfig:
    enabled: bool = True
    num_envs: int = 256
    minimum_envs: int = 16
    maximum_envs: int = 4096
    alignment: int = 8
    headroom_fraction: float = 0.15
    headroom_mib: int = 512


@dataclass(frozen=True)
class MemoryCalibration:
    fixed_bytes: int
    per_environment_bytes: int
    compilation_workspace_bytes: int = 0


def query_nvidia_memory_bytes() -> tuple[int, int]:
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()[0]
    total_mib, free_mib = (int(value.strip()) for value in output.split(","))
    return total_mib*1024*1024, free_mib*1024*1024


def choose_environment_count(*, config: AdaptiveEnvironmentConfig,
                             calibration: MemoryCalibration,
                             total_bytes: int, free_bytes: int) -> int:
    reserve = max(int(total_bytes*config.headroom_fraction),
                  config.headroom_mib*1024*1024)
    usable = free_bytes-reserve-calibration.fixed_bytes-calibration.compilation_workspace_bytes
    per_env = max(1, calibration.per_environment_bytes)
    capacity = max(0, usable//per_env)
    if not config.enabled:
        if config.num_envs > capacity:
            raise InsufficientGpuMemory(
                f"requested {config.num_envs} environments but conservative capacity is {capacity}"
            )
        return config.num_envs
    candidate = min(config.maximum_envs, int(capacity))
    candidate = (candidate//config.alignment)*config.alignment
    if candidate < config.minimum_envs:
        raise InsufficientGpuMemory(
            f"capacity {candidate} is below minimum {config.minimum_envs} environments"
        )
    return candidate


def calibration_from_probes(*, envs_a: int, peak_a: int,
                            envs_b: int, peak_b: int,
                            workspace_bytes: int = 0) -> MemoryCalibration:
    if envs_a <= 0 or envs_b <= envs_a or peak_b <= peak_a:
        raise ValueError("memory probes must be increasing")
    per_env = math.ceil((peak_b-peak_a)/(envs_b-envs_a))
    fixed = max(0, peak_a-per_env*envs_a)
    return MemoryCalibration(fixed, per_env, max(0, workspace_bytes))
