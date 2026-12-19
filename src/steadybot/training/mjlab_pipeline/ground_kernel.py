"""Single-pass MuJoCo height queries for Universal C sensor and reward sampling."""
import torch
import warp as wp

from .terrain import HALF, N, STEP

# Match the separate FP32 products and sums in the PyTorch reference.
wp.set_module_options({"fuse_fp": False})


@wp.kernel
def _sample(grid: wp.array(dtype=float), xy: wp.array2d(dtype=float),
            origins: wp.array2d(dtype=float), samples: int, out: wp.array(dtype=float)):
    i = wp.tid()
    px = xy[i, 0]
    py = xy[i, 1]
    if samples > 0:
        world = i // samples
        px -= origins[world, 0]
        py -= origins[world, 1]
    u = (px + float(HALF)) / STEP
    v = (py + float(HALF)) / STEP
    if not wp.isfinite(u) or not wp.isfinite(v):
        out[i] = u + v
        return
    x = wp.clamp(int(u), 0, N - 2)
    y = wp.clamp(int(v), 0, N - 2)
    a = wp.clamp(u - float(x), 0.0, 1.0)
    b = wp.clamp(v - float(y), 0.0, 1.0)
    k = y * N + x
    out[i] = (grid[k] * (1.0 - wp.max(a, b)) + grid[k + N + 1] * wp.min(a, b)
              + grid[k + 1] * wp.max(a - b, 0.0) + grid[k + N] * wp.max(b - a, 0.0))


def sample(grid, xy, origins=None):
    points = xy.reshape(-1, 2)
    out = xy.new_empty(points.shape[0])
    wp.launch(_sample, dim=out.numel(), inputs=[
        wp.from_torch(grid), wp.from_torch(points), wp.from_torch(origins) if origins is not None else None,
        out.numel() // len(origins) if origins is not None else 0, wp.from_torch(out)
    ], stream=wp.stream_from_torch(torch.cuda.current_stream(xy.device)))
    return out.view(xy.shape[:-1])
