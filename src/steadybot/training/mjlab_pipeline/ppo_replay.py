"""Fixed-shape transformer replay for ReachPoint PPO."""

from types import SimpleNamespace

import torch


def world_slice(index, width, batches, interleave):
    # Both teachers and some Jump Mix tasks occupy contiguous world ranges.
    # A strided view mixes them without breaking any time sequence.
    if interleave:
        return slice(index, None, batches)
    return slice(index * width, (index + 1) * width)


def world_batches(storage, context, batches, epochs, interleave=False, order=None):
    width = storage.num_envs // batches
    for _ in range(epochs):
        for index in (range(batches) if order is None else order):
            worlds = world_slice(index, width, batches, interleave)
            yield SimpleNamespace(
                observations=storage.observations[:, worlds],
                actions=storage.actions[:, worlds],
                values=storage.values[:, worlds],
                advantages=storage.advantages[:, worlds],
                returns=storage.returns[:, worlds],
                old_actions_log_prob=storage.actions_log_prob[:, worlds],
                old_distribution_params=tuple(p[:, worlds] for p in storage.distribution_params),
                context=context[:, worlds], dones=storage.dones[:, worlds],
            )


class ReplayGraph:
    """Capture gradients only. Adaptive LR, KL stopping and Adam stay live."""

    def __init__(self):
        self.warmup = 3
        self.graph = None

    @torch.inference_mode()
    def refresh_buffers(self, algo):
        # RSL-RL replaces the normalizer's std tensor during collection.
        # Keep the addresses used by the captured graph current each rollout.
        if self.graph is not None:
            for model, buffers in self.buffers:
                for name, current in model.named_buffers():
                    if current is not buffers[name]:
                        buffers[name].copy_(current)

    def run(self, algo, batch, head, keep=None):
        if not hasattr(self, "stream"):
            self.stream = torch.cuda.Stream(device=batch.actions.device)
        if self.warmup or keep is not None:
            # Keep filtered backward passes on the capture stream too.
            # Autograd may retain AccumulateGrad nodes across minibatches.
            if keep is None:
                self.warmup -= 1
            current = torch.cuda.current_stream(batch.actions.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = algo._gradients(batch, head, slice(None) if keep is None else keep, True)
            current.wait_stream(self.stream)
            result.record_stream(current)
            return result

        if self.graph is None:
            # Graph inputs must own stable storage even when the rollout is reused.
            self.batch = SimpleNamespace(**{
                name: (tuple(p.clone() for p in value) if isinstance(value, tuple)
                       else value.clone()) for name, value in vars(batch).items()
            })
            self.head = torch.tensor([head], device=batch.actions.device)
            self.buffers = [(m, dict(m.named_buffers())) for m in (algo.actor, algo.critic)]
            self.graph = torch.cuda.CUDAGraph()
            algo.optimizer.zero_grad(set_to_none=True)
            # The rollout graph may have initialized CUDA RNG bookkeeping
            # in inference mode. Only the captured PPO math needs autograd.
            with torch.cuda.device(batch.actions.device), torch.inference_mode():
                with torch.cuda.graph(self.graph, stream=self.stream), torch.inference_mode(False):
                    self.metrics = algo._gradients(self.batch, self.head, slice(None), True)
                    self.mean = algo.actor.output_mean.detach()
            self.grads = [(p, p.grad) for group in algo.optimizer.param_groups for p in group["params"]]
            print("[PPO] CUDA graph captured for reset-aware replay", flush=True)
        else:
            for name, value in vars(batch).items():
                dest = getattr(self.batch, name)
                if isinstance(value, tuple):
                    for dst, src in zip(dest, value, strict=True):
                        dst.copy_(src)
                else:
                    dest.copy_(value)
            self.head.fill_(head)
            # A filtered eager update may have replaced .grad between replays.
            for param, grad in self.grads:
                param.grad = grad
        with torch.inference_mode():
            self.graph.replay()
        return self.metrics
