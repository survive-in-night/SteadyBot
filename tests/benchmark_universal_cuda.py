"""Compare Universal C replay and rolling inference with a trusted local checkpoint."""

import argparse
import os
import statistics

import torch
import mjlab.tasks  # noqa: F401 - register SteadyBot before importing its policy

from test_universal import model
from steadybot.training.mjlab_pipeline.precision import configure_precision


def timed(fn, repeats):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def measure(checkpoint, fused, worlds, batch, st=False):
    os.environ["STEADYBOT_UC_ST"] = "1" if st else "0"
    os.environ["STEADYBOT_UC_FUSED"] = "1" if fused else "0"
    actor = model().cuda()
    actor.load_state_dict(checkpoint)
    configure_precision(actor, "bf16", "int8", "int8")
    torch.manual_seed(42)
    x = torch.randn(96, batch, 60, device="cuda")
    done = torch.rand(96, batch, 1, device="cuda") < 0.03
    context = actor.empty_state(x, batch).normal_()
    context[-1, :, 0] = 96

    def replay():
        actor.zero_grad(set_to_none=True)
        z = actor.sequence(
            x, context[:-1], context[-1, :, 0], done, return_state=not fused
        )[0]
        actions = actor.mlp(actor.actor_features(z))
        (
            actions.square().mean() + 0.1 * actor.velocity_prediction.square().mean()
        ).backward()
        return actions.detach()

    torch.cuda.reset_peak_memory_stats()
    actions = replay().cpu()
    grad = torch.cat(
        [p.grad.flatten() for p in actor.parameters() if p.grad is not None]
    ).cpu()
    peak = torch.cuda.max_memory_allocated() / 2**20
    replay_ms = timed(replay, 30)
    with torch.inference_mode():
        sample = torch.randn(worlds, 60, device="cuda")
        actor.diagnostics = True
        actor({"actor": sample})
        trajectory = []
        for i in range(155):
            trajectory.append(actor.step(sample).clone())
            if i == 72:
                actor.reset(torch.arange(worlds, device="cuda") % 3 == 0)
        step_ms = timed(lambda: actor.step(sample), 50)
    print(
        f"st={st} fused={fused} replay={replay_ms:.3f} ms peak={peak:.1f} MiB rollout={step_ms:.3f} ms"
    )
    return actions, grad, torch.stack(trajectory).cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--worlds", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument(
        "--st",
        action="store_true",
        help="Compare pass fusion against the previous Triton path",
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=False, map_location="cpu")[
        "actor_state_dict"
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        ref, fast = [
            measure(
                state, args.st or enabled, args.worlds, args.batch, args.st and enabled
            )
            for enabled in (False, True)
        ]
    for index in (0, 2):
        torch.testing.assert_close(ref[index], fast[index], rtol=0, atol=0)
    error = (ref[1] - fast[1]).norm() / ref[1].norm()
    print(f"Actions identical. Relative gradient error {error:.6g}")
    if not error < 5e-4:
        raise RuntimeError("Gradient parity check failed")
