"""CUDA replay for the fixed four-channel Universal C attention heads.

Match the reference FP32 products and softmax reduction order on the policy path. In
particular, changing reduction order there can flip a later INT8 rounding.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _normalize_scores(
    X,
    Q,
    K,
    Valid,
    Y,
    L: tl.constexpr,
    C: tl.constexpr,
    GROUP: tl.constexpr,
    B: tl.constexpr,
):
    # Reproduce the descending XOR reduction in CUDA's short-row softmax.
    rows = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, C)[None, :]
    idx = rows[:, None] * L + j
    if Q is None:
        x = tl.load(X + idx, j < L, -float("inf"))
    else:
        # Match the FP32 CUDA reduction for each fixed temporal layout.
        # Local GEMM rounds each product. Single-head GEMV uses two FMA pairs.
        if GROUP == 32:
            qi = rows // 4 * 24 + rows % 4 * 4
            ki = (rows[:, None] // 4 * L + j) * 4
            x = tl.full((B, C), 0.0, tl.float32)
            for channel in tl.static_range(4):
                q = tl.load(Q + qi + channel)
                k = tl.load(K + ki + channel, j < L, 0.0)
                x += q[:, None] * k
        else:
            qi = rows * 24
            ki = idx * 4
            x = tl.full((B, C), 0.0, tl.float32)
            for channel in tl.static_range(0, 4, 2):
                q0 = tl.load(Q + qi + channel)
                q1 = tl.load(Q + qi + channel + 1)
                k0 = tl.load(K + ki + channel, j < L, 0.0)
                k1 = tl.load(K + ki + channel + 1, j < L, 0.0)
                x += tl.fma(q1[:, None], k1, q0[:, None] * k0)
        x = tl.where(j < L, x, -float("inf"))
    x = x * 0.5
    if Valid is not None:
        ok = tl.load(Valid + (rows[:, None] // GROUP) * L + j, j < L, 1)
        x = tl.where(ok, x, -1.0e9)
    e = libdevice.exp(x - tl.max(x, 1)[:, None])
    if C == 32:
        a = tl.sum(tl.reshape(e, (B, 2, 16)), 1)
        b = tl.sum(tl.reshape(a, (B, 2, 8)), 1)
    elif C == 16:
        b = tl.sum(tl.reshape(e, (B, 2, 8)), 1)
    else:
        b = e
    d = tl.sum(tl.reshape(b, (B, 2, 4)), 1)
    g = tl.sum(tl.reshape(d, (B, 2, 2)), 1)
    y = libdevice.div_rn(e, tl.sum(g, 1)[:, None])
    tl.store(Y + idx, y, j < L)


def _normalize(scores, q, k, valid, out, group):
    length = out.shape[-1]
    _normalize_scores[(out.numel() // length // 8,)](
        scores,
        q,
        k,
        valid,
        out,
        length,
        triton.next_power_of_2(length),
        group,
        8,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


def _weights(q, k, valid):
    length = k.shape[-2]
    packed = (
        q.stride()[-3:] == (24, 4, 1)
        and q.stride(1) == 8 * 24
        and q.stride(0) == q.size(1) * 8 * 24
        and (q.shape[-2], length) in ((4, 17), (1, 13), (1, 21))
    )
    group = 8 * q.shape[-2]
    if packed:
        out = q.new_empty(*q.shape[:-1], length)
        return _normalize(None, q, k, valid, out, group)
    scores = q @ k.transpose(-2, -1)
    return _normalize(scores, None, None, valid, torch.empty_like(scores), group)


class SpatialScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        out = _normalize(scores, None, None, None, torch.empty_like(scores), 1)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, dy):
        (w,) = ctx.saved_tensors
        return torch.ops.aten._softmax_backward_data(dy, w, -1, w.dtype) * 0.5


@triton.jit
def _gather(
    H,
    S,
    Lag,
    Cos,
    Sin,
    K,
    V,
    Current,
    Cursor,
    N: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    # N is the number of world/token pairs per time step.
    t = tl.program_id(1)
    r = tl.program_id(0) * B + tl.arange(0, B)
    i = r // L
    j = r % L
    mask = i < N
    lag = tl.load(Lag + j, j < M, 0)
    if Current is None:
        step = t + P - lag
    else:
        step = (tl.load(Cursor) + P - lag) % P
    off = (step * N + i) * 8
    if L != M:
        # The four summary slots belong to the current query, not history.
        off = tl.where(j < M, off, (t * N + i) * 32 + (j - M) * 8)
    for c in tl.static_range(2):
        a = tl.load(H + off + c, mask & (j < M), 0.0)
        b = tl.load(H + off + 2 + c, mask & (j < M), 0.0)
        v = tl.load(H + off + 4 + c, mask & (j < M), 0.0)
        u = tl.load(H + off + 6 + c, mask & (j < M), 0.0)
        if Current is not None:
            # Slot zero has not been committed to the ring yet.
            a = tl.where(j == 0, tl.load(Current + i * 8 + c, mask, 0.0), a)
            b = tl.where(j == 0, tl.load(Current + i * 8 + 2 + c, mask, 0.0), b)
            v = tl.where(j == 0, tl.load(Current + i * 8 + 4 + c, mask, 0.0), v)
            u = tl.where(j == 0, tl.load(Current + i * 8 + 6 + c, mask, 0.0), u)
        if L != M:
            a += tl.load(S + off + c, mask & (j >= M), 0.0)
            b += tl.load(S + off + 2 + c, mask & (j >= M), 0.0)
            v += tl.load(S + off + 4 + c, mask & (j >= M), 0.0)
            u += tl.load(S + off + 6 + c, mask & (j >= M), 0.0)
        cos = tl.load(Cos + 2 * j + c)
        sin = tl.load(Sin + 2 * j + c)
        out = (t * N * L + r) * 4 + c
        tl.store(K + out, a * cos + b * sin, mask)
        tl.store(K + out + 2, b * cos - a * sin, mask)
        tl.store(V + out, v, mask)
        tl.store(V + out + 2, u, mask)


@triton.jit
def _back(
    Q,
    K,
    V,
    W,
    DY,
    Cos,
    Sin,
    DQ,
    DKV,
    DS,
    N: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    HEADS: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    t = tl.program_id(1)
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = t * N + i
    j = tl.arange(0, C)[None, :]
    valid = (i[:, None] < N) & (j < L)
    kv = (row[:, None] * L + j) * 4
    k0 = tl.load(K + kv, valid, 0.0)
    k1 = tl.load(K + kv + 1, valid, 0.0)
    k2 = tl.load(K + kv + 2, valid, 0.0)
    k3 = tl.load(K + kv + 3, valid, 0.0)
    v0 = tl.load(V + kv, valid, 0.0)
    v1 = tl.load(V + kv + 1, valid, 0.0)
    v2 = tl.load(V + kv + 2, valid, 0.0)
    v3 = tl.load(V + kv + 3, valid, 0.0)
    dk0 = tl.full((B, C), 0.0, tl.float32)
    dk1 = tl.full((B, C), 0.0, tl.float32)
    dk2 = tl.full((B, C), 0.0, tl.float32)
    dk3 = tl.full((B, C), 0.0, tl.float32)
    dv0 = tl.full((B, C), 0.0, tl.float32)
    dv1 = tl.full((B, C), 0.0, tl.float32)
    dv2 = tl.full((B, C), 0.0, tl.float32)
    dv3 = tl.full((B, C), 0.0, tl.float32)
    for h in tl.static_range(HEADS):
        off = (row * HEADS + h) * 4
        w = tl.load(W + (row[:, None] * HEADS + h) * L + j, valid, 0.0)
        g0 = tl.load(DY + off, i < N, 0.0)[:, None]
        g1 = tl.load(DY + off + 1, i < N, 0.0)[:, None]
        g2 = tl.load(DY + off + 2, i < N, 0.0)[:, None]
        g3 = tl.load(DY + off + 3, i < N, 0.0)[:, None]
        dw = g0 * v0 + g1 * v1 + g2 * v2 + g3 * v3
        ds = w * (dw - tl.sum(w * dw, 1)[:, None]) * 0.5
        tl.store(DQ + off, tl.sum(ds * k0, 1), i < N)
        tl.store(DQ + off + 1, tl.sum(ds * k1, 1), i < N)
        tl.store(DQ + off + 2, tl.sum(ds * k2, 1), i < N)
        tl.store(DQ + off + 3, tl.sum(ds * k3, 1), i < N)
        dk0 += ds * tl.load(Q + off, i < N, 0.0)[:, None]
        dk1 += ds * tl.load(Q + off + 1, i < N, 0.0)[:, None]
        dk2 += ds * tl.load(Q + off + 2, i < N, 0.0)[:, None]
        dk3 += ds * tl.load(Q + off + 3, i < N, 0.0)[:, None]
        dv0 += w * g0
        dv1 += w * g1
        dv2 += w * g2
        dv3 += w * g3
    c0 = tl.load(Cos + j * 2, j < L, 0.0)
    c1 = tl.load(Cos + j * 2 + 1, j < L, 0.0)
    s0 = tl.load(Sin + j * 2, j < L, 0.0)
    s1 = tl.load(Sin + j * 2 + 1, j < L, 0.0)
    values = (
        dk0 * c0 - dk2 * s0,
        dk1 * c1 - dk3 * s1,
        dk2 * c0 + dk0 * s0,
        dk3 * c1 + dk1 * s1,
        dv0,
        dv1,
        dv2,
        dv3,
    )
    for c in tl.static_range(8):
        tl.store(
            DKV + ((t * M + j) * N + i[:, None]) * 8 + c, values[c], valid & (j < M)
        )
        if L != M:
            tl.store(
                DS + (row[:, None] * 4 + j - M) * 8 + c, values[c], valid & (j >= M)
            )


class _Temporal(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, history, summary, lag, cos, sin, valid, past, current, cursor, st
    ):
        t, n, tokens, heads, _ = q.shape
        slots, m = cos.shape[0], lag.numel()
        k = q.new_empty(t, n, tokens, slots, 4)
        v = torch.empty_like(k)
        _gather[(triton.cdiv(n * tokens * slots, 128), t)](
            history,
            summary,
            lag,
            cos,
            sin,
            k,
            v,
            current,
            cursor,
            n * tokens,
            slots,
            past,
            m,
            128,
            enable_fp_fusion=False,
        )
        w = (
            _weights(q, k, valid)
            if st
            else (
                (q @ k.transpose(-2, -1) * 0.5)
                .masked_fill(~valid[:, :, None, None, :], -1e9)
                .softmax(-1)
            )
        )
        ctx.save_for_backward(q, k, v, w, lag, cos, sin)
        ctx.past = past
        # Auxiliary attention maps are diagnostics only. PPO differentiates
        # through the weighted outputs, including the full softmax Jacobian.
        ctx.mark_non_differentiable(w)
        ctx.set_materialize_grads(False)
        return w @ v, w

    @staticmethod
    def backward(ctx, dy, _):
        q, k, v, w, lag, cos, sin = ctx.saved_tensors
        t, n, tokens, heads, _ = q.shape
        slots, m = cos.shape[0], lag.numel()
        dq = torch.empty_like(q, memory_format=torch.contiguous_format)
        dkv = q.new_empty(t * m, n, tokens, 8)
        ds = q.new_empty(t, n, tokens, 4, 8) if slots != m else None
        _back[(triton.cdiv(n * tokens, 16), t)](
            q.contiguous(),
            k,
            v,
            w,
            dy.contiguous(),
            cos,
            sin,
            dq,
            dkv,
            ds,
            n * tokens,
            slots,
            m,
            heads,
            16,
            triton.next_power_of_2(slots),
        )
        dh = q.new_zeros(t + ctx.past, n, tokens, 8)
        index = torch.arange(ctx.past, ctx.past + t, device=q.device)[:, None] - lag
        dh.index_add_(0, index.flatten(), dkv)
        return dq, dh, ds, None, None, None, None, None, None, None, None


def temporal(q, history, age, past, summary, window, ring):
    valid = age[..., None] >= window.lag
    if window.summary:
        valid = torch.cat(
            (valid, age[..., None] >= torch.arange(1, 5, device=q.device) * 32), -1
        )
    current, cursor = (None, None) if ring is None else ring
    return _Temporal.apply(
        q,
        history.contiguous(),
        summary.contiguous() if summary is not None else None,
        window.lag,
        window.cos,
        window.sin,
        valid,
        past,
        current.contiguous() if current is not None else None,
        cursor,
        window.st,
    )


@triton.jit
def _rms16(X, W, Y, Inv, Delta, Pass, Residual):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.reshape(tl.load(X + idx), (16, 16))
    if Delta is not None:
        x += tl.reshape(tl.load(Delta + idx), (16, 16))
        if Pass is not None:
            x += tl.load(Pass + tl.arange(0, 16))[None, :]
        tl.store(Residual + idx, tl.reshape(x, (256,)))
    # Match the FP32 reduction tree used by torch.mean on 16 contiguous
    # channels. A single tl.sum over all channels has a different order.
    a = tl.sum(tl.reshape(x * x, (16, 2, 8)), 1)
    b = tl.sum(tl.reshape(a, (16, 2, 4)), 1)
    c = tl.sum(tl.reshape(b, (16, 2, 2)), 1)
    inv = tl.rsqrt(tl.sum(c, 1) * 0.0625 + 1.0e-6)
    weight = tl.load(W + tl.arange(0, 16))
    tl.store(Inv + tl.program_id(0) * 16 + tl.arange(0, 16), inv)
    tl.store(Y + idx, tl.reshape(x * inv[:, None] * weight[None, :], (256,)))


class FusedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        y = torch.empty_like(x)
        inv = x.new_empty((*x.shape[:-1], 1))
        _rms16[(x.numel() // 256,)](
            x, weight, y, inv, None, None, None, enable_fp_fusion=False
        )
        ctx.save_for_backward(x, weight, inv)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, inv = ctx.saved_tensors
        g = dy * w
        dw = (dy * (x * inv)).sum_to_size(w.shape)
        dinv = (g * x).sum(-1, True)
        dx = g * inv + (dinv * (-0.5) * inv.pow(3) / 16) * (2 * x)
        return dx, dw


class PassBoundary(torch.autograd.Function):
    """Finish one attention pass and normalize the next in a single launch."""

    @staticmethod
    def forward(ctx, x, delta, embedding, weight):
        residual = torch.empty_like(x)
        norm = torch.empty_like(x)
        inv = x.new_empty((*x.shape[:-1], 1))
        _rms16[(x.numel() // 256,)](
            x,
            weight,
            norm,
            inv,
            delta,
            embedding,
            residual,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(residual, weight, inv)
        ctx.embedding = embedding is not None
        return residual, norm

    @staticmethod
    def backward(ctx, dr, dn):
        dx, dw = FusedRMS.backward(ctx, dn)
        dx = dx + dr
        return dx, dx, dx.sum_to_size(16) if ctx.embedding else None, dw


@triton.jit
def _swiglu(X, Y, A):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    off = (idx // 32) * 64 + idx % 32
    x = tl.load(X + off)
    gate = tl.load(X + off + 32)
    value = libdevice.div_rn(x, 1.0 + libdevice.exp(-x))
    tl.store(Y + idx, value * gate)
    if A is not None:
        tl.store(A + idx, value)


class FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.new_empty((*x.shape[:-1], 32))
        a = torch.empty_like(y) if x.requires_grad else None
        _swiglu[(y.numel() // 256,)](x, y, a)
        ctx.save_for_backward(x, a)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, a = ctx.saved_tensors
        value, gate = x.chunk(2, -1)
        return torch.cat((torch.ops.aten.silu_backward(dy * gate, value), dy * a), -1)
