"""Cross-shaped causal attention. KV rows belong to one physical token and one world."""

import os
import torch
from torch import nn
import torch.nn.functional as F
from .transformer import SpatialPursuitTransformer

WIDTHS = (6, 9, 9, 9, 9, 6, 6, 6)


class RMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(16))
        self.fused = os.getenv("STEADYBOT_UC_FUSED", "0") == "1"
        self.st = os.getenv("STEADYBOT_UC_ST", "0") == "1"

    def forward(self, x):
        if (
            self.fused
            and x.is_cuda
            and x.dtype == torch.float32
            and x.is_contiguous()
            and x.numel() % 256 == 0
            and not torch.onnx.is_in_onnx_export()
        ):
            from .universal_cuda import FusedRMS

            return FusedRMS.apply(x, self.weight)
        if getattr(self, "export_precision", False):
            a = x.double()
            return (a / (a.square().mean(-1, True) + 1e-6).sqrt() * self.weight.double()).float()
        return x * torch.rsqrt(x.float().square().mean(-1, True) + 1e-6) * self.weight


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RMS()
        self.qkv = nn.Linear(16, 24, bias=False)
        self.out = nn.Linear(16, 16, bias=False)
        self.ff = nn.Sequential(RMS(), nn.Linear(16, 64, bias=False))
        self.down = nn.Linear(32, 16, bias=False)

    def finish(self, x, value, following=None, embedding=None):
        x = x + self.out(value.flatten(-2))
        pair = self.ff(x)
        if (
            self.norm.fused
            and pair.is_cuda
            and pair.dtype == torch.float32
            and pair.is_contiguous()
            and pair.numel() % 512 == 0
            and not torch.onnx.is_in_onnx_export()
        ):
            from .universal_cuda import FusedSwiGLU

            delta = self.down(FusedSwiGLU.apply(pair))
            if (
                following is not None
                and self.norm.st
                and x.is_contiguous()
                and delta.is_contiguous()
                and delta.dtype == x.dtype
            ):
                from .universal_cuda import PassBoundary

                return PassBoundary.apply(x, delta, embedding, following.norm.weight)
        else:
            a, b = pair.chunk(2, -1)
            if getattr(self, "export_precision", False):
                delta = self.down((a.double() * b.double() / (1 + (-a.double()).exp())).float())
            else:
                delta = self.down(F.silu(a) * b)
        x = x + delta
        if following is None:
            return x
        if embedding is not None:
            x = x + embedding
        return x, None

    def project(self, x, normalized=None):
        q, kv = self.qkv(self.norm(x) if normalized is None else normalized).split(
            (16, 8), -1
        )
        # Ring entries are stored in FP16. Use identical K/V precision for
        # current keys and historical keys during both collection and replay.
        if kv.is_cuda:
            kv = kv.half().float()
        return q.unflatten(-1, (4, 4)), kv

    def spatial(self, x, following=None, embedding=None, normalized=None):
        q, kv = self.project(x, normalized)
        k, v = kv.chunk(2, -1)
        scores = q.transpose(-2, -3) @ k.unsqueeze(-3).transpose(-1, -2)
        if (
            self.norm.fused
            and self.norm.st
            and q.is_cuda
            and q.dtype == torch.float32
            and not torch.onnx.is_in_onnx_export()
        ):
            from .universal_cuda import SpatialScores

            weights = SpatialScores.apply(scores)
        else:
            weights = (scores * 0.5).float().softmax(-1)
        y = weights @ v.unsqueeze(-3)
        return self.finish(x, y.transpose(-2, -3), following, embedding), weights


class Window(nn.Module):
    def __init__(self, stride, count, summary=False):
        super().__init__()
        lag = torch.arange(count + 1) * stride
        self.register_buffer("lag", lag)
        self.summary = summary
        self.fused = os.getenv("STEADYBOT_UC_FUSED", "0") == "1"
        self.st = os.getenv("STEADYBOT_UC_ST", "0") == "1"
        if summary:
            lag = torch.cat((lag, torch.arange(4) * 32 + 16))
        angle = lag.float()[:, None] * torch.tensor([1.0, 0.01])
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def forward(self, q, history, age, past, summary=None, ring=None):
        if (
            self.fused
            and q.is_cuda
            and q.dtype == torch.float32
            and (ring is None or not torch.is_grad_enabled())
            and not torch.onnx.is_in_onnx_export()
        ):
            from .universal_cuda import temporal

            return temporal(q, history, age, past, summary, self, ring)
        # Relative RoPE applied to keys only. No dense time-by-time attention matrix.
        end = torch.arange(q.shape[0], device=q.device) + past
        index = end[:, None] - self.lag
        if ring is not None:
            current, cursor = ring
            indices = (cursor - self.lag[1:]) % past
            rows = torch.cat(
                (current, history.index_select(0, indices).float()), 0
            ).permute(1, 2, 0, 3)[None]
        else:
            rows = (
                history.index_select(0, index.flatten())
                .reshape(q.shape[0], -1, q.shape[1], 8, 8)
                .permute(0, 2, 3, 1, 4)
            )
        valid = age[..., None] >= self.lag
        if self.summary:
            rows = torch.cat((rows, summary), -2)
            valid = torch.cat(
                (valid, age[..., None] >= torch.arange(1, 5, device=q.device) * 32), -1
            )
        k, v = rows.chunk(2, -1)
        a, b = k.chunk(2, -1)
        k = torch.cat((a * self.cos + b * self.sin, b * self.cos - a * self.sin), -1)
        weights = (
            (q @ k.transpose(-2, -1) * 0.5)
            .float()
            .masked_fill(~valid[:, :, None, None, :], -1e9)
            .softmax(-1)
        )
        return weights @ v, weights


class Universal(SpatialPursuitTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 60:
            raise ValueError("Universal C requires the 60-channel hardware profile")
        self.embedding = nn.ModuleList(nn.Linear(n, 16) for n in WIDTHS)
        self.ids = nn.Parameter(torch.randn(8, 16) * 0.02)
        self.passes = nn.Parameter(torch.randn(2, 16) * 0.02)
        self.blocks = nn.ModuleList(Block() for _ in range(3))
        self.local = Window(1, 16)
        self.scales = nn.ModuleList(
            Window(s, c, True) for s, c in ((1, 8), (1, 16), (4, 16), (8, 16))
        )
        # Small initial policy gain keeps quantization boundary crossings
        # below PPO's KL guard. Exploration still comes from the Gaussian.
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.1)
            self.mlp[-1].bias.zero_()
        self.graph = None
        self.diagnostics = False
        self.register_buffer(
            "units",
            torch.tensor(
                [0.1] * 3
                + [0.2] * 3
                + ([0.1] * 3 + [0.2] * 3 + [1.0, 0.02, 1.0]) * 4
                + [1.0, 0.02, 1.0] * 4
                + [1.0] * 6
            ),
        )

    def empty_state(self, x, worlds):
        return x.new_zeros(
            145, worlds, 64, dtype=torch.float16 if x.is_cuda else torch.float32
        )

    def sequence(self, observations, memory, lengths, dones=None, *, return_state=True):
        t, n = observations.shape[:2]
        age = lengths.reshape(1, n).long()
        if dones is not None:
            step = torch.arange(t, device=observations.device)[:, None]
            boundaries = F.pad(dones[:-1].reshape(t - 1, n).long(), (0, 0, 1, 0)) * step
            last = boundaries.cummax(0).values
            age = step + torch.where(last > 0, -last, age)
        chunks = (observations * self.units).split(WIDTHS, -1)
        x = (
            torch.stack([proj(part) for proj, part in zip(self.embedding, chunks)], -2)
            + self.ids
        )
        first, shared, last = self.blocks
        (x, norm), spatial = first.spatial(x, shared, self.passes[0])
        q, kv = shared.project(x, norm)
        history = torch.cat((memory[:16].reshape(16, n, 8, 8).float(), kv.float()))
        y, local = self.local(q, history, age, 16)
        x, norm = shared.finish(x, y, shared, self.passes[1])
        (x, norm), cross = shared.spatial(x, last, normalized=norm)
        q, kv = last.project(x, norm)
        long = torch.cat((memory[16:].reshape(128, n, 8, 8).float(), kv.float()))
        # Four disjoint completed 32-step segments, never including current input.
        prefix = F.pad(long.cumsum(0), (0, 0, 0, 0, 0, 0, 1, 0))
        summaries = torch.stack(
            [
                (prefix[i + 32 : i + 32 + t] - prefix[i : i + t]) / 32
                for i in (96, 64, 32, 0)
            ],
            -2,
        )
        heads = [
            w(q[..., i : i + 1, :], long, age, 128, summaries)
            for i, w in enumerate(self.scales)
        ]
        x = last.finish(x, torch.cat([v for v, _ in heads], -2))

        # PPO replays complete windows and discards the next recurrent state.
        nxt = (
            torch.cat((history[-16:], long[-128:])).flatten(-2)
            if return_state
            else None
        )
        return x.flatten(-2), nxt, (age[-1] + 1).clamp_max(128)

    def step(self, x):
        # Ring cursor is a device scalar so replay advances inside a CUDA graph.
        n = x.shape[0]
        age = self._memory[-1, :, 0][None]
        short = self._memory[:16].view(16, n, 8, 8)
        long = self._memory[16:144].view(128, n, 8, 8)
        chunks = (x * self.units).split(WIDTHS, -1)
        h = (
            torch.stack([proj(part) for proj, part in zip(self.embedding, chunks)], 1)[
                None
            ]
            + self.ids
        )
        first, shared, last = self.blocks
        (h, norm), spatial = first.spatial(h, shared, self.passes[0])
        q, kv = shared.project(h, norm)
        y, local = self.local(q, short, age, 16, ring=(kv, self.cursor))
        short.index_copy_(0, self.cursor % 16, kv.to(short.dtype))
        h, norm = shared.finish(h, y, shared, self.passes[1])
        (h, norm), cross = shared.spatial(h, last, normalized=norm)
        q, kv = last.project(h, norm)
        summaries = self.sums.permute(1, 2, 0, 3)[None] / 32
        if self.local.fused:
            summaries = summaries.contiguous()
        heads = [
            w(q[..., i : i + 1, :], long, age, 128, summaries, (kv, self.cursor))
            for i, w in enumerate(self.scales)
        ]
        h = last.finish(h, torch.cat([v for v, _ in heads], -2))
        if self.diagnostics:
            self.attention = tuple(
                a[0].detach() for a in (spatial, local, cross, *(a for _, a in heads))
            )
        departing = long.index_select(0, (self.cursor - self.edges) % 128).float()
        rounded = kv.to(long.dtype)
        self.sums.add_(torch.cat((rounded.float(), departing[:-1])) - departing)
        long.index_copy_(0, self.cursor % 128, rounded)
        self.cursor.add_(1).remainder_(128)
        self._memory[-1, :, 0].copy_((age[0] + 1).clamp_max(128))
        return self.mlp(self.actor_features(h[0].flatten(-2)))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        x = obs[self.obs_groups[0]]
        if masks is not None or hidden_state is not None:
            raise ValueError("Universal C requires world replay")
        if self._memory is None or self._memory.size(1) != len(x):
            self._memory = self.empty_state(x, len(x))
            self.graph = None
            self.warm = False
            self.cursor = torch.zeros(1, device=x.device, dtype=torch.long)
            self.edges = torch.arange(1, 5, device=x.device) * 32
            self.sums = x.new_zeros(4, len(x), 8, 8)
        if (
            x.is_cuda
            and self.cache_backend == "graph"
            and self.warm
            and not torch.is_grad_enabled()
        ):
            for m in self.modules():
                if getattr(m, "hardware", False):
                    m.refresh_int8()
            if self.graph is None:
                self.static = x.clone()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self.step(self.static)
                    self.pred = self.velocity_prediction
            self.static.copy_(x)
            self.graph.replay()
            self.velocity_prediction = self.pred
            out = self.output.clone()
        else:
            out = self.step(x)
            self.warm = True
        if self.distribution is None:
            return out
        if stochastic_output:
            self.distribution.update(out)
            return self.distribution.sample()
        return self.distribution.deterministic_output(out)

    def replay_worlds(self, obs, state, dones):
        z, _, _ = self.sequence(
            obs[self.obs_groups[0]],
            state[:-1],
            state[-1, :, 0],
            dones,
            return_state=False,
        )
        self.distribution.update(self.mlp(self.actor_features(z)))

    def get_hidden_state(self):
        if self._memory is None:
            return None
        order = torch.cat(
            (
                (torch.arange(16, device=self.cursor.device) + self.cursor) % 16,
                16 + (torch.arange(128, device=self.cursor.device) + self.cursor) % 128,
                self.cursor * 0 + 144,
            )
        )
        return self._memory.index_select(0, order)

    def reset(self, dones=None, hidden_state=None):
        if hidden_state is not None:
            self._memory = hidden_state.clone()
            self.cursor = torch.zeros(1, device=self._memory.device, dtype=torch.long)
            self.edges = torch.arange(1, 5, device=self.cursor.device) * 32
            self.sums = (
                self._memory[16:144].view(4, 32, -1, 8, 8).float().sum(1).flip(0)
            )
            self.warm = False
            self.graph = None
        elif self._memory is not None:
            if dones is None:
                self._memory.zero_()
                self.sums.zero_()
            else:
                self._memory[-1, :, 0].masked_fill_(dones.reshape(-1).bool(), 0)

    def detach_hidden_state(self, dones=None):
        pass
