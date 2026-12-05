"""Hot-reloads an atomically published NPZ actor during training."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from steadybot.training.checkpoint import load_checkpoint


class ReloadingNpzPolicy:
    def __init__(self, path: str | Path, *, input_size: int = 45,
                 output_size: int = 8) -> None:
        self.path = Path(path).resolve()
        self.input_size = input_size
        self.output_size = output_size
        self._mtime_ns = -1
        self._policy = None
        self.metadata = {}

    def _reload_if_changed(self) -> None:
        try:
            mtime = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if mtime == self._mtime_ns:
            return
        policy, metadata = load_checkpoint(self.path)
        if policy.input_size != self.input_size or policy.output_size != self.output_size:
            raise ValueError("preview checkpoint tensor schema mismatch")
        self._policy, self.metadata, self._mtime_ns = policy, metadata, mtime
        print(
            f"loaded training checkpoint update={metadata.get('update', '?')} "
            f"reward={metadata.get('mean_reward', '?')}"
        )

    def infer(self, observation: np.ndarray) -> np.ndarray:
        self._reload_if_changed()
        if self._policy is None:
            return np.zeros(self.output_size, np.float32)
        return self._policy.infer(observation)


class ZeroPolicy:
    def __init__(self, input_size=45, output_size=8) -> None:
        self.input_size, self.output_size = input_size, output_size

    def infer(self, observation):
        return np.zeros(self.output_size, np.float32)
