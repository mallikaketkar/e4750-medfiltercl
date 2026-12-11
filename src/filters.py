"""Host-side wrappers that run the Sobel and bilateral kernels through KernelRunner.

Tests, metrics and benchmarks all call these, so every experiment launches a kernel with
the same arguments. Each returns (output, Timing), like KernelRunner.run, so it can go
straight into bench/harness.bench_gpu.

    runner = KernelRunner()
    edges, t = run_sobel(runner, batch, "tiled", local_size=(16, 16))
    smooth, t = run_bilateral(runner, batch, R=2, mode="native_exp")
    smooth, t = run_bilateral(runner, batch, R=2, variant="tiled")
"""
from __future__ import annotations

import numpy as np
import pyopencl as cl

from cpu_baselines import DEFAULT_SIGMA_R, SOBEL_X, SOBEL_Y
from weights import default_sigma, gaussian_1d, gaussian_2d

# Sobel variant name -> (kernel file, kernel function name)
SOBEL_VARIANTS = {
    "naive": ("kernels/sobel_naive.cl", "sobel_naive"),
    "const": ("kernels/sobel_const.cl", "sobel_const"),
    "tiled": ("kernels/sobel_tiled.cl", "sobel_tiled"),
}


def sobel_tile_bytes(local_size, R: int = 1) -> int:
    """Bytes of local memory for one work-group's tile plus its halo.

    Args:
        local_size: work-group size (lx, ly).
        R: halo radius (1 for a 3x3 filter).

    Returns:
        (lx + 2R) * (ly + 2R) * 4 bytes (float32).
    """
    lx, ly = local_size[0], local_size[1]
    return (lx + 2 * R) * (ly + 2 * R) * np.dtype(np.float32).itemsize


# Gaussian variant name -> (kernel file, kernel function name(s)). The separable variant
# runs two kernels (row pass, then column pass) through KernelRunner.run_two_pass.
GAUSS_VARIANTS = {
    "naive": ("kernels/gauss_naive.cl", "gauss_naive"),
    "const": ("kernels/gauss_const.cl", "gauss_const"),
    "tiled": ("kernels/gauss_tiled.cl", "gauss_tiled"),
    "sep": ("kernels/gauss_sep.cl", ("gauss_sep_row", "gauss_sep_col")),
}


def run_gauss(runner, image, R: int, variant: str = "naive", local_size=(16, 16),
              sigma: float | None = None):
    """Gaussian blur of radius R on the GPU.

    Args:
        runner: a KernelRunner.
        image: slice (H, W) or batch (N, H, W), float32.
        R: filter radius; the window is (2R + 1) x (2R + 1).
        variant: "naive", "const", "tiled" or "sep".
        local_size: work-group size (lx, ly); required for "tiled".
        sigma: Gaussian sigma in pixels; defaults to R / 2 (weights.default_sigma).

    Returns:
        (output, Timing), as for run_sobel. For "sep", kernel_ms is the sum of both passes.
    """
    if variant not in GAUSS_VARIANTS:
        raise ValueError(f"unknown Gaussian variant {variant!r}; choose from {list(GAUSS_VARIANTS)}")
    path, name = GAUSS_VARIANTS[variant]
    if variant == "sep":
        return runner.run_two_pass(path, name[0], name[1], image, buffers=[gaussian_1d(R, sigma)],
                                   scalars=[np.int32(R)], local_size=local_size)
    scalars = [np.int32(R)]
    if variant == "tiled":
        if local_size is None:
            raise ValueError("the tiled kernel needs an explicit local_size to size its tile")
        nbytes = sobel_tile_bytes(local_size, R)  # same tile-plus-halo formula, radius R
        if nbytes > runner.device.local_mem_size:
            raise ValueError(f"tile needs {nbytes} B of local memory; device has "
                             f"{runner.device.local_mem_size} B")
        scalars = [cl.LocalMemory(nbytes), np.int32(R)]
    return runner.run(path, name, image, buffers=[gaussian_2d(R, sigma)], scalars=scalars,
                      local_size=local_size)


def run_sobel(runner, image, variant: str = "naive", local_size=(16, 16)):
    """Sobel gradient magnitude on the GPU.

    Args:
        runner: a KernelRunner.
        image: slice (H, W) or batch (N, H, W), float32.
        variant: "naive", "const" or "tiled".
        local_size: work-group size (lx, ly) which is required for "tiled".

    Returns:
        (output, Timing): the edge map, same shape as image, and the transfer and kernel
        times from KernelRunner.
    """
    if variant not in SOBEL_VARIANTS:
        raise ValueError(f"unknown Sobel variant {variant!r}; choose from {list(SOBEL_VARIANTS)}")
    path, name = SOBEL_VARIANTS[variant]
    scalars = []
    if variant == "tiled":
        # tiled kernel gets its local-memory tile as an argument
        # size depends on the work-group size so the host must know the work-group size in advance
        if local_size is None:
            raise ValueError("the tiled kernel needs an explicit local_size to size its tile")
        nbytes = sobel_tile_bytes(local_size)
        if nbytes > runner.device.local_mem_size:  # fail clearly instead of a CL error
            raise ValueError(f"tile needs {nbytes} B of local memory; device has "
                             f"{runner.device.local_mem_size} B")
        scalars = [cl.LocalMemory(nbytes)]  # allocates nbytes of __local memory per group
    # weight arrays go in as extra buffers
    # each kernel declares them __global or __constant itself, so the host call is the same for every variant
    return runner.run(path, name, image, buffers=[SOBEL_X, SOBEL_Y], scalars=scalars,
                      local_size=local_size)


# Bilateral variant name -> (kernel file, kernel function name). Both kernels compute the
# same filter; "tiled" loads each work-group's tile plus halo into local memory first.
BILATERAL_VARIANTS = {
    "naive": ("kernels/bilateral.cl", "bilateral"),
    "tiled": ("kernels/bilateral_tiled.cl", "bilateral_tiled"),
}

# Bilateral build mode -> compiler options. Both variants use the same EXP macro, so every
# mode works with every variant.
BILATERAL_MODES = {
    "exp": (),                                 # full-precision exp, the reference build
    "native_exp": ("-DUSE_NATIVE_EXP",),       # switches the EXP macro to native_exp
    "fast_relaxed": ("-cl-fast-relaxed-math",),  # exp, but the compiler may relax float maths
}


def run_bilateral(runner, image, R: int, sigma_s: float | None = None,
                  sigma_r: float = DEFAULT_SIGMA_R, mode: str = "exp", local_size=(16, 16),
                  variant: str = "naive"):
    """Bilateral filter on the GPU.

    Args:
        runner: a KernelRunner.
        image: slice (H, W) or batch (N, H, W), float32.
        R: filter radius; the window is (2R + 1) x (2R + 1).
        sigma_s: spatial sigma in pixels; defaults to R / 2, as for the Gaussian.
        sigma_r: range sigma in intensity units.
        mode: "exp", "native_exp" or "fast_relaxed" (see BILATERAL_MODES).
        local_size: work-group size (lx, ly), or None to let OpenCL choose; required for
            "tiled".
        variant: "naive" or "tiled" (see BILATERAL_VARIANTS).

    Returns:
        (output, Timing), as for run_sobel.
    """
    if mode not in BILATERAL_MODES:
        raise ValueError(f"unknown bilateral mode {mode!r}; choose from {list(BILATERAL_MODES)}")
    if variant not in BILATERAL_VARIANTS:
        raise ValueError(f"unknown bilateral variant {variant!r}; "
                         f"choose from {list(BILATERAL_VARIANTS)}")
    sigma_s = default_sigma(R) if sigma_s is None else sigma_s
    path, name = BILATERAL_VARIANTS[variant]
    # Scalars must have the exact C types the kernel expects (int, float), hence the casts.
    # KernelRunner caches each build, so switching modes compiles each one only once.
    scalars = [np.int32(R), np.float32(sigma_s), np.float32(sigma_r)]
    if variant == "tiled":
        # Like the tiled Gaussian: the tile plus an R-pixel halo, sized from the work-group.
        if local_size is None:
            raise ValueError("the tiled kernel needs an explicit local_size to size its tile")
        nbytes = sobel_tile_bytes(local_size, R)  # same tile-plus-halo formula, radius R
        if nbytes > runner.device.local_mem_size:  # fail clearly instead of a CL error
            raise ValueError(f"tile needs {nbytes} B of local memory; device has "
                             f"{runner.device.local_mem_size} B")
        scalars = [cl.LocalMemory(nbytes), *scalars]  # the tile comes first, as in the kernel
    return runner.run(path, name, image, scalars=scalars, local_size=local_size,
                      options=BILATERAL_MODES[mode])
