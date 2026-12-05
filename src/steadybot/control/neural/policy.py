"""Policy runtime boundary and a dependency-light MLP implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import numpy as np


class PolicyRuntime(Protocol):
    input_size: int
    output_size: int
    def infer(self, observation: np.ndarray) -> np.ndarray: ...


@dataclass
class NumpyMlpPolicy:
    """Reference actor used for export parity and unit tests."""

    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]
    observation_mean: np.ndarray
    observation_std: np.ndarray

    @property
    def input_size(self) -> int:
        return int(self.observation_mean.size)

    @property
    def output_size(self) -> int:
        return int(self.biases[-1].size)

    def infer(self, observation: np.ndarray) -> np.ndarray:
        x = (np.asarray(observation, dtype=np.float32)-self.observation_mean) / np.maximum(
            self.observation_std, np.float32(1e-6)
        )
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            x = np.tanh(x @ weight + bias)
        return np.tanh(x @ self.weights[-1] + self.biases[-1]).astype(np.float32)
