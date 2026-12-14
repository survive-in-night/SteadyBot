"""ONNX Runtime adapter kept outside the control/domain layers."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


class OnnxPolicy:
    def __init__(self, model_path: str | Path, manifest_path: str | Path,
                 *, expected_schema_hash: str, intra_op_threads: int | None = None,
                 expected_control_mode: str = "torque") -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX Runtime is required for neural inference; install the "
                "project's 'inference' optional dependencies"
            ) from exc
        self.model_path = Path(model_path)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if manifest.get("control_mode", "torque") != expected_control_mode:
            raise ValueError("ONNX control mode mismatch: joint angles cannot be applied as torques")
        if manifest["schema_hash"] != expected_schema_hash:
            raise ValueError("policy morphology/observation schema hash mismatch")
        self.input_size = int(manifest["input_size"])
        self.output_size = int(manifest["output_size"])
        options = ort.SessionOptions()
        if intra_op_threads is not None:
            if intra_op_threads < 0:
                raise ValueError("intra_op_threads must be nonnegative")
            options.intra_op_num_threads = intra_op_threads
        elif manifest.get("memory_shape"):
            options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = str(manifest.get("input_name", "observation"))
        self.output_name = str(manifest.get("output_name", "action"))

        self.memory_length_input = manifest.get("memory_length_input", True)
        self.memory_shape = manifest.get("memory_shape")
        self.reset()

    def reset(self):
        if self.memory_shape:
            self.memory = np.zeros(self.memory_shape, dtype=np.float32)
            self.length = np.zeros(1, dtype=np.int64)

    def infer(self, observation: np.ndarray) -> np.ndarray:
        batch = np.asarray(observation, dtype=np.float32).reshape(1, self.input_size)
        if self.memory_shape:
            if not self.memory_length_input:
                action, self.memory = self.session.run([self.output_name,"next_memory"], {self.input_name:batch,"memory":self.memory})
                return action.reshape(self.output_size)
            action, self.memory, self.length = self.session.run([self.output_name, "next_memory", "next_length"],
                {self.input_name: batch, "memory": self.memory, "length": self.length})
            return action.reshape(self.output_size)
        result = self.session.run([self.output_name], {self.input_name: batch})[0]
        return np.asarray(result, dtype=np.float32).reshape(self.output_size)
