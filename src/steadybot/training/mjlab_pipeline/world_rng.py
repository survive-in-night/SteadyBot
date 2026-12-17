"""Stateless counter-based random streams evaluated entirely on the env device."""

from __future__ import annotations

import torch
import warp as wp


@wp.kernel
def _scalar_samples(ids: wp.array(dtype=wp.int64), counters: wp.array(dtype=wp.int64),
                    seed: wp.int64, result: wp.array(dtype=float)):
    index = wp.tid()
    value = seed + wp.int64(1000003) * ids[index] + wp.int64(97409) * counters[index]
    value = value ^ (value >> wp.int64(16))
    value = (value * wp.int64(0x45D9F3B)) & wp.int64(0x7FFFFFFF)
    value = value ^ (value >> wp.int64(15))
    value = (value * wp.int64(0x45D9F3B)) & wp.int64(0x7FFFFFFF)
    value = value ^ (value >> wp.int64(16))
    result[index] = float(value) * (1.0 / 2147483648.0)


def _unit_samples(
    env, world_ids: torch.Tensor, counters: torch.Tensor, stream: int | torch.Tensor,
    shape: tuple[int, ...] = (),
) -> torch.Tensor:
    """Deterministic independent samples without CPU generators or synchronization."""
    ids = world_ids.to(device=env.device, dtype=torch.int64)
    if getattr(env, "paired_trials", 0):
        ids = ids.remainder(env.paired_trials)
    ctr = counters.to(device=env.device, dtype=torch.int64)
    if ids.is_cuda and not shape and isinstance(stream, int) and ids.numel() and ids.shape == ctr.shape and ids.ndim == 1:
        result = torch.empty_like(ids, dtype=torch.float32)
        wp.launch(_scalar_samples, dim=ids.numel(), inputs=[
            wp.from_torch(ids), wp.from_torch(ctr), int(env.cfg.seed or 0) + 7919 * stream,
            wp.from_torch(result)], stream=wp.stream_from_torch(torch.cuda.current_stream(ids.device)))
        return result
    tail = 1
    for dimension in shape:
        tail *= dimension
    lane = torch.arange(tail, device=env.device, dtype=torch.int64)
    value = (
        int(env.cfg.seed or 0)
        + 1_000_003 * ids[:, None]
        + 97_409 * ctr[:, None]
        + 7_919 * (stream.reshape(-1, 1) if isinstance(stream, torch.Tensor) else int(stream))
        + 104_729 * lane[None, :]
    )
    value = value ^ (value >> 16)
    value = (value * 0x45D9F3B) & 0x7FFFFFFF
    value = value ^ (value >> 15)
    value = (value * 0x45D9F3B) & 0x7FFFFFFF
    value = value ^ (value >> 16)
    result = value.to(torch.float64).mul_(1.0 / 2147483648.0).to(torch.float32)
    return result.reshape((ids.numel(),) + shape) if shape else result[:, 0]


def uniform_batch(
    env, world_ids: torch.Tensor, counters: torch.Tensor, stream: int,
    low: float, high: float, shape: tuple[int, ...] = (),
) -> torch.Tensor:
    return _unit_samples(env, world_ids, counters, stream, shape).mul(high - low).add(low)


def uniform(
    env, world_id: int, counter: int, stream: int, low: float, high: float,
    shape: tuple[int, ...] = (),
) -> torch.Tensor:
    ids = torch.as_tensor([world_id], device=env.device, dtype=torch.long)
    counters = torch.as_tensor([counter], device=env.device, dtype=torch.long)
    return uniform_batch(env, ids, counters, stream, low, high, shape)[0]
