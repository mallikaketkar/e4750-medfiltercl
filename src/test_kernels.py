"""Correctness tests: every GPU kernel against its CPU reference, through check() (tol 1e-4).

Each kernel is tested on
  * a noisy synthetic 400 x 400 batch (noise gives every pixel a real gradient), and
  * an odd-sized batch (397 x 413), so the rounded-up global size and the early
    return for out-of-range work-items are exercised,
with several work-group sizes. Exits with status 1 if anything fails, so run_all.py stops.

Usage:
    python src/test_kernels.py
"""
import sys

import numpy as np

import cpu_baselines as cpu
from check import check
from filters import SOBEL_VARIANTS, run_sobel
from noise import add_rician
from run_kernel import KernelRunner
from synthetic import make_batch

# Work-group sizes to test: square, small, and non-square. All are at most 256 work-items,
# the T4's limit for these kernels.
LOCAL_SIZES = [(16, 16), (8, 8), (32, 8)]


def test_inputs() -> dict[str, np.ndarray]:
    """Two test batches: a regular 400 x 400 one and an odd-sized one.

    Returns:
        {label: batch}. Both have 5% Rician noise, so edges and flat areas both appear.
    """
    noisy = add_rician(make_batch(4, 400), sigma=0.05, seed=1)
    # 397 and 413 are not multiples of any work-group size, so some work-items fall
    # outside the image and must be skipped correctly
    odd = add_rician(make_batch(2, 413)[:, :397, :], sigma=0.05, seed=2)  # H = 397, W = 413
    return {"400x400 x4": noisy, "397x413 x2": odd}


def test_sobel(runner: KernelRunner, inputs: dict) -> list:
    """Every Sobel variant, on every input, at every work-group size, vs the CPU Sobel.

    Returns:
        List of CheckResult.
    """
    results = []
    for label, batch in inputs.items():
        ref = cpu.sobel(batch)  # CPU reference, computed once per input
        for variant in SOBEL_VARIANTS:
            for ls in LOCAL_SIZES:
                out, _ = run_sobel(runner, batch, variant, local_size=ls)
                results.append(check(out, ref, name=f"sobel_{variant} {label} wg {ls[0]}x{ls[1]}"))
    return results


def main() -> None:
    runner = KernelRunner()
    print(f"Device: {runner.device.name}")
    inputs = test_inputs()
    results = test_sobel(runner, inputs)
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        sys.exit(1)  # non-zero exit status makes run_all.py stop here


if __name__ == "__main__":
    main()
