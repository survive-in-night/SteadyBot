"""ONNX latency benchmark suitable for Raspberry Pi deployment checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np

from steadybot.domain.motion import DEFAULT_MORPHOLOGY
from steadybot.infrastructure.neural.onnx_policy import OnnxPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--iterations", type=int, default=2000)
    args = parser.parse_args()
    policy = OnnxPolicy(args.model, args.manifest,
                        expected_schema_hash=DEFAULT_MORPHOLOGY.schema_hash)
    observation = np.zeros(policy.input_size, np.float32)
    for _ in range(50):
        policy.infer(observation)
    samples = []
    for _ in range(args.iterations):
        start = time.perf_counter_ns()
        policy.infer(observation)
        samples.append((time.perf_counter_ns()-start)/1e6)
    samples.sort()
    report = {
        "iterations": len(samples),
        "mean_ms": statistics.mean(samples),
        "p50_ms": samples[int(0.50*(len(samples)-1))],
        "p99_ms": samples[int(0.99*(len(samples)-1))],
        "passes_50hz": samples[int(0.99*(len(samples)-1))] < 20.0,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
