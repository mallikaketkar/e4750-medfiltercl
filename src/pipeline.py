"""Denoise-then-edge pipeline on the GPU: Gaussian blur followed by Sobel edge strength.

Three ways to run the same pipeline, all returning (edges, Timing):

  run_fused     one kernel (kernels/pipeline_fused.cl): blur and Sobel from local memory,
                the blurred image never touches global memory.
  run_unfused   separate kernels back to back (any Gaussian variant, then any Sobel
                variant). The blurred image stays in a GPU buffer between them, so there
                is still only one upload and one download.
  run_roundtrip the naive host pattern: run the Gaussian, copy the blurred image back to
                the host, upload it again and run the Sobel. Shows what keeping
                intermediates on the GPU saves.

All three compute cpu_baselines.sobel(cpu_baselines.gaussian(x, R)) within 1e-4.
"""
from __future__ import annotations

import numpy as np
import pyopencl as cl

from cpu_baselines import SOBEL_X, SOBEL_Y
from filters import GAUSS_VARIANTS, SOBEL_VARIANTS, run_gauss, run_sobel, sobel_tile_bytes
from run_kernel import Timing, as_batch
from weights import gaussian_1d, gaussian_2d

FUSED = ("kernels/pipeline_fused.cl", "pipeline_fused")
FLOAT = np.dtype(np.float32).itemsize


def fused_tile_bytes(local_size, R: int) -> tuple[int, int]:
    """Local memory for the fused kernel: (input tile bytes, blurred tile bytes)."""
    lx, ly = local_size[0], local_size[1]
    return ((lx + 2 * R + 2) * (ly + 2 * R + 2) * FLOAT, (lx + 2) * (ly + 2) * FLOAT)


def run_fused(runner, image, R: int, local_size=(16, 16)):
    """Gaussian (radius R) then Sobel in a single kernel launch. Returns (edges, Timing)."""
    if local_size is None:
        raise ValueError("the fused kernel needs an explicit local_size to size its tiles")
    in_bytes, blur_bytes = fused_tile_bytes(local_size, R)
    if in_bytes + blur_bytes > runner.device.local_mem_size:
        raise ValueError(f"fused tiles need {in_bytes + blur_bytes} B of local memory; "
                         f"device has {runner.device.local_mem_size} B")
    return runner.run(*FUSED, image, buffers=[gaussian_2d(R), SOBEL_X, SOBEL_Y],
                      scalars=[cl.LocalMemory(in_bytes), cl.LocalMemory(blur_bytes), np.int32(R)],
                      local_size=local_size)


def _gauss_launches(runner, R, variant, local_size, timing):
    """Kernels and extra arguments for one Gaussian variant: [(kernel, args), ...]."""
    path, name = GAUSS_VARIANTS[variant]
    if variant == "sep":
        w = runner.upload(gaussian_1d(R), timing)
        return [(runner.kernel(path, name[0]), [w, np.int32(R)]),
                (runner.kernel(path, name[1]), [w, np.int32(R)])]
    w = runner.upload(gaussian_2d(R), timing)
    extra = [w, np.int32(R)]
    if variant == "tiled":
        extra = [w, cl.LocalMemory(sobel_tile_bytes(local_size, R)), np.int32(R)]
    return [(runner.kernel(path, name), extra)]


def _sobel_launch(runner, variant, local_size, timing):
    """Kernel and extra arguments for one Sobel variant."""
    path, name = SOBEL_VARIANTS[variant]
    extra = [runner.upload(SOBEL_X, timing), runner.upload(SOBEL_Y, timing)]
    if variant == "tiled":
        extra.append(cl.LocalMemory(sobel_tile_bytes(local_size)))
    return runner.kernel(path, name), extra


def run_unfused(runner, image, R: int, gauss: str = "sep", sobel: str = "tiled",
                local_size=(16, 16)):
    """Gaussian variant then Sobel variant as separate launches, intermediates on the GPU.

    Returns (edges, Timing); kernel_ms is the sum of every launch.
    """
    batch = as_batch(image)
    n, h, w = batch.shape
    timing = Timing()
    launches = _gauss_launches(runner, R, gauss, local_size, timing)
    launches.append(_sobel_launch(runner, sobel, local_size, timing))
    src = runner.upload(batch, timing)
    for kernel, extra in launches:
        dst = runner.empty(batch.nbytes)  # each pass writes a fresh GPU buffer
        runner.launch(kernel, batch.shape, local_size, [src, dst, *extra, np.int32(w), np.int32(h)],
                      timing)
        src = dst
    out = runner.download(src, batch.shape, timing)
    return (out[0] if np.ndim(image) == 2 else out), timing


def run_roundtrip(runner, image, R: int, gauss: str = "sep", sobel: str = "tiled",
                  local_size=(16, 16)):
    """Gaussian, copy back to the host, upload again, Sobel. Returns (edges, Timing)."""
    blurred, t1 = run_gauss(runner, image, R, gauss, local_size=local_size)
    edges, t2 = run_sobel(runner, blurred, sobel, local_size=local_size)
    return edges, Timing(t1.h2d_ms + t2.h2d_ms, t1.kernel_ms + t2.kernel_ms, t1.d2h_ms + t2.d2h_ms)
