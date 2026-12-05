"""Host-side wrappers that run the Sobel kernels through KernelRunner.

Tests, metrics and benchmarks all call these, so every experiment launches a kernel with
the same arguments. Each returns (output, Timing), like KernelRunner.run, so it can go
straight into bench/harness.bench_gpu.

    runner = KernelRunner()
    edges, t = run_sobel(runner, batch, "naive", local_size=(16, 16))
"""
from __future__ import annotations

from cpu_baselines import SOBEL_X, SOBEL_Y

# Sobel variant name -> (kernel file, kernel function name). Adding a variant here is
# enough for the tests to pick it up.
SOBEL_VARIANTS = {
    "naive": ("kernels/sobel_naive.cl", "sobel_naive"),
}


def run_sobel(runner, image, variant: str = "naive", local_size=(16, 16)):
    """Sobel gradient magnitude on the GPU.

    Args:
        runner: a KernelRunner.
        image: slice (H, W) or batch (N, H, W), float32.
        variant: "naive" (more variants are added to SOBEL_VARIANTS later).
        local_size: work-group size (lx, ly), or None to let OpenCL choose.

    Returns:
        (output, Timing): the edge map, same shape as image, and the transfer and kernel
        times from KernelRunner.
    """
    if variant not in SOBEL_VARIANTS:
        raise ValueError(f"unknown Sobel variant {variant!r}; choose from {list(SOBEL_VARIANTS)}")
    path, name = SOBEL_VARIANTS[variant]
    # The weight arrays go in as extra buffers; each kernel declares them __global (later
    # variants can declare them __constant with no change on the host side).
    return runner.run(path, name, image, buffers=[SOBEL_X, SOBEL_Y],
                      local_size=local_size)

