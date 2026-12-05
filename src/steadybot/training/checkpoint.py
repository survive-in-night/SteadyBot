"""Portable compact-MLP checkpoint format."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from steadybot.control.neural.policy import NumpyMlpPolicy


def save_checkpoint(path: str | Path, policy: NumpyMlpPolicy, metadata: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "observation_mean": policy.observation_mean,
        "observation_std": policy.observation_std,
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    for index, (weight, bias) in enumerate(zip(policy.weights, policy.biases)):
        arrays[f"weight_{index}"] = weight
        arrays[f"bias_{index}"] = bias
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def save_rollout_preview(path: str | Path, qpos: np.ndarray, metadata: dict, *,
                         task_ids: np.ndarray | None = None,
                         scene_parameters: np.ndarray | None = None,
                         episode_ids: np.ndarray | None = None,
                         model_variants: np.ndarray | None = None) -> None:
    """Atomically publish a small, real sample of the latest GPU rollout."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as stream:
        arrays = {
            "qpos": np.asarray(qpos, dtype=np.float32),
            "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
        }
        if task_ids is not None:
            arrays["task_ids"] = np.asarray(task_ids, dtype=np.int32)
        if scene_parameters is not None:
            arrays["scene_parameters"] = np.asarray(scene_parameters, dtype=np.float32)
        if episode_ids is not None:
            arrays["episode_ids"] = np.asarray(episode_ids, dtype=np.int32)
        if model_variants is not None:
            arrays["model_variants"] = np.asarray(model_variants, dtype=np.int32)
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load_checkpoint(path: str | Path) -> tuple[NumpyMlpPolicy, dict]:
    raw = np.load(Path(path), allow_pickle=False)
    indices = sorted(int(key.split("_")[1]) for key in raw.files if key.startswith("weight_"))
    policy = NumpyMlpPolicy(
        weights=tuple(np.asarray(raw[f"weight_{i}"], dtype=np.float32) for i in indices),
        biases=tuple(np.asarray(raw[f"bias_{i}"], dtype=np.float32) for i in indices),
        observation_mean=np.asarray(raw["observation_mean"], dtype=np.float32),
        observation_std=np.asarray(raw["observation_std"], dtype=np.float32),
    )
    return policy, json.loads(str(raw["metadata_json"]))
