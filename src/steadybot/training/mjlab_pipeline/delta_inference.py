"""Single-launch FP32 delta memory update for CUDA rollout and inference."""

import torch
import warp as wp


@wp.kernel
def _update(
    memory: wp.array4d(dtype=wp.float32),
    qkv: wp.array2d(dtype=wp.float16),
    gates: wp.array2d(dtype=wp.float16),
    updated: wp.array4d(dtype=wp.float32),
    output: wp.array3d(dtype=wp.float32),
):
    b, h, row = wp.tid()
    base = h * 48
    alpha = 1.0 / (1.0 + wp.exp(-float(gates[b, h])))
    beta = 1.0 / (1.0 + wp.exp(-float(gates[b, h+4])))
    norm_k = float(0.0)
    norm_q = float(0.0)
    predicted = float(0.0)
    for col in range(16):
        k = float(qkv[b, base + 16 + col])
        q = float(qkv[b, base + col])
        norm_k += k*k
        norm_q += q*q
        predicted += alpha * memory[b, h, row, col] * k
    inv_k = 1.0 / wp.max(wp.sqrt(norm_k), 1.0e-12)
    correction = beta * (float(qkv[b, base+32+row]) - predicted*inv_k)
    value = float(0.0)
    for col in range(16):
        k = float(qkv[b, base+16+col])*inv_k
        element = alpha * memory[b, h, row, col] + correction*k
        updated[b, h, row, col] = element
        value += element * float(qkv[b, base+col])
    value /= wp.max(wp.sqrt(norm_q), 1.0e-12)
    output[b, h, row] = value


def recurrent_step(memory, qkv, gates):
    wp.init()
    updated = torch.empty_like(memory)
    output = memory.new_empty(memory.shape[:3])
    tensors = (memory, qkv, gates, updated, output)
    wp.launch(_update, dim=output.shape, inputs=[wp.from_torch(t) for t in tensors],
              stream=wp.stream_from_torch(torch.cuda.current_stream(memory.device)))
    return output, updated
