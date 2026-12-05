"""Compare the four transformer step implementations on a saved SteadyBot actor."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict

from steadybot.training.mjlab_pipeline.transformer import RecurrentTransformer


@torch.inference_mode(False)
def benchmark(checkpoint, output, repeats, steps, profile=False):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    results = {}
    for batch in (1, 16, 256):
        torch.manual_seed(42)
        obs = TensorDict({"actor": torch.randn(batch, 53, device="cuda")}, batch_size=[batch])
        actor = RecurrentTransformer(obs, {"actor": ["actor"]}, "actor", 8,
            hidden_dims=(128, 128), activation="tanh",
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2}).cuda().eval()
        actor.load_state_dict(weights)
        samples = {}
        with torch.inference_mode():
            for repeat in range(repeats):
                modes = ["reference", "torch", "fused", "graph"]
                shift = repeat % len(modes)
                for mode in modes[shift:] + modes[:shift]:
                    actor.reset()
                    actor.cache_backend = mode
                    for _ in range(32):
                        actor(obs)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    wall = []
                    for _ in range(steps):
                        start = time.perf_counter_ns()
                        actor(obs)
                        torch.cuda.synchronize()
                        wall.append((time.perf_counter_ns() - start) * 1e-6)
                    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                              for _ in range(steps)]
                    for start, end in events:
                        start.record()
                        actor(obs)
                        end.record()
                    torch.cuda.synchronize()
                    device = [start.elapsed_time(end) for start, end in events]
                    series = samples.setdefault(mode, [])
                    series.append(dict(p50_ms=float(np.median(wall)), p99_ms=float(np.percentile(wall, 99)),
                                device_p50_ms=float(np.median(device)), device_p99_ms=float(np.percentile(device, 99)),
                                peak_mib=torch.cuda.max_memory_allocated() / 2**20))
            results[str(batch)] = samples
            output.write_text(json.dumps(results, indent=2))
            print(batch, {mode: runs[-1]["p50_ms"] for mode, runs in samples.items()}, flush=True)
            if profile:
                for mode in ("reference", "fused", "graph"):
                    actor.reset()
                    actor.cache_backend = mode
                    for _ in range(20):
                        actor(obs)
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=list(torch.profiler.supported_activities()
                            & {torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA})) as trace:
                        for _ in range(8):
                            actor(obs)
                        torch.cuda.synchronize()
                    trace.export_chrome_trace(str(output.with_name(f"profile-{batch}-{mode}.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    benchmark(args.checkpoint, args.output, args.repeats, args.steps, args.profile)
