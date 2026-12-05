"""Measure full actor and replay time after the paired GPU experiment finishes."""
import json
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from steadybot.training.mjlab_pipeline.delta_actor import DeltaActor
from steadybot.training.mjlab_pipeline.transformer import RecurrentTransformer


def benchmark(out):
    device = torch.device("cuda")
    torch.manual_seed(42)
    results = {}
    for cls in (MLPModel, RecurrentTransformer, DeltaActor):
        name = cls.__name__
        stats = results[name] = {}
        for batch in (1, 256):
            width = 45 if cls is MLPModel else 53
            obs = TensorDict({"actor":torch.randn(batch,width,device=device)},batch_size=[batch])
            actor = cls(obs,{"actor":["actor"]},"actor",8,hidden_dims=(128,128),activation="tanh").to(device)
            with torch.inference_mode():
                for _ in range(20):
                    actor(obs)
                torch.cuda.synchronize()
                import time
                samples = []
                torch.cuda.reset_peak_memory_stats()
                for _ in range(100):
                    t = time.perf_counter()
                    actor(obs)
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter()-t)*1000)
                stats[f"batch_{batch}"] = {"p50_ms":float(np.median(samples)),
                    "p95_ms":float(np.percentile(samples,95)), "commands_per_s":1000*batch/np.mean(samples),
                    "peak_mib":torch.cuda.max_memory_allocated()/2**20}
            sequence = obs.expand(24,batch).contiguous()
            masks = torch.ones(24,batch,device=device,dtype=torch.bool)
            variants = (False,True) if cls is DeltaActor else (False,)
            for chunked in variants:
                def replay():
                    actor.zero_grad()
                    if cls is DeltaActor:
                        state = torch.zeros(2,batch,4,16,16,device=device)
                        y,_ = actor.sequence(sequence["actor"],state,chunked)
                        output = actor.mlp(y)
                    else:
                        output = actor(sequence,masks=masks)
                    output.square().mean().backward()
                replay()
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(5):
                    replay()
                torch.cuda.synchronize()
                stats[f"replay_{batch}_{'chunk' if chunked else 'reference'}_ms"] = (time.perf_counter()-t)*200
    actor = DeltaActor(obs,{"actor":["actor"]},"actor",8,hidden_dims=(128,128),activation="tanh").to(device)
    with torch.inference_mode():
        state = torch.zeros(2,1,4,16,16,device=device)
        rounded = state.clone()
        maximum = torch.zeros((),device=device)
        finite = torch.ones((),device=device,dtype=torch.bool)
        for _ in range(10000):
            x = torch.randn(1,1,53,device=device)
            y,state = actor.sequence(x,state)
            other,rounded = actor.sequence(x,rounded.half().float())
            maximum = torch.maximum(maximum,(actor.mlp(y)-actor.mlp(other)).abs().max())
            finite &= torch.isfinite(state).all() & torch.isfinite(rounded).all() & torch.isfinite(y).all()
        results["long_sequence"] = {"steps":10000,"finite":bool(finite),"max_action_delta_rounding_memory":float(maximum)}
        if not bool(finite):
            raise RuntimeError("nonfinite recurrent memory in endurance check")
    Path(out).write_text(json.dumps(results,indent=2))
