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
from filters import (BILATERAL_MODES, BILATERAL_VARIANTS, GAUSS_VARIANTS, SOBEL_VARIANTS,
                     run_bilateral, run_gauss, run_sobel)
from noise import add_rician
from pipeline import run_fused, run_roundtrip, run_unfused
from run_kernel import KernelRunner
from synthetic import make_batch

# Work-group sizes to test: square, small, and non-square. All are at most 256 work-items,
# the T4's limit for these kernels.
LOCAL_SIZES = [(16, 16), (8, 8), (32, 8)]
BILATERAL_RADII = (1, 2, 4, 7)  # filter sizes 3, 5, 9, 15
GAUSS_RADII = (1, 2, 4, 7)      # filter sizes 3, 5, 9, 15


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


def test_gauss(runner: KernelRunner, inputs: dict) -> list:
    """Every Gaussian variant, at every filter size and work-group size, vs the SciPy Gaussian.

    Returns:
        List of CheckResult.
    """
    results = []
    for label, batch in inputs.items():
        for R in GAUSS_RADII:
            ref = cpu.gaussian(batch, R)  # CPU reference, computed once per input and radius
            for variant in GAUSS_VARIANTS:
                for ls in LOCAL_SIZES:
                    out, _ = run_gauss(runner, batch, R, variant, local_size=ls)
                    results.append(check(out, ref, name=f"gauss_{variant} R={R} {label} "
                                                        f"wg {ls[0]}x{ls[1]}"))
    return results


def test_pipeline(runner: KernelRunner, inputs: dict) -> list:
    """Fused, unfused and round-trip Gaussian + Sobel pipelines vs the CPU pipeline.

    Returns:
        List of CheckResult.
    """
    results = []
    for label, batch in inputs.items():
        for R in GAUSS_RADII:
            ref = cpu.sobel(cpu.gaussian(batch, R))
            for ls in LOCAL_SIZES:
                tag = f"R={R} {label} wg {ls[0]}x{ls[1]}"
                out, _ = run_fused(runner, batch, R, ls)
                results.append(check(out, ref, name=f"pipeline fused {tag}"))
                for gauss in GAUSS_VARIANTS:
                    out, _ = run_unfused(runner, batch, R, gauss, "tiled", ls)
                    results.append(check(out, ref, name=f"pipeline unfused {gauss} {tag}"))
                out, _ = run_roundtrip(runner, batch, R, "sep", "tiled", ls)
                results.append(check(out, ref, name=f"pipeline roundtrip sep {tag}"))
    return results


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


def test_bilateral(runner: KernelRunner, inputs: dict) -> list:
    """Both bilateral variants (naive and tiled): the exp build must match the exact
    reference within 1e-4. The tiled variant is also run at every work-group size, since
    its tile depends on it.

    native_exp and -cl-fast-relaxed-math are approximations by design, so they are not
    held to 1e-4 here; their error is measured in src/metrics.py. This only checks that
    they run and stay sane: finite, and within 1.0 of the reference (a loose bound, since
    the image spans [0, 1]; NaN or inf counts as infinite error and fails).

    Returns:
        List of CheckResult.
    """
    results = []
    for label, batch in inputs.items():
        # Full-precision build: strict 1e-4 check at every filter size.
        for R in BILATERAL_RADII:
            ref = cpu.bilateral(batch, R)
            out, _ = run_bilateral(runner, batch, R, mode="exp")
            results.append(check(out, ref, name=f"bilateral exp R={R} {label}"))
            # tiled: every work-group size, because the tile size depends on it
            for ls in LOCAL_SIZES:
                out, _ = run_bilateral(runner, batch, R, mode="exp", local_size=ls,
                                       variant="tiled")
                results.append(check(out, ref, name=f"bilateral_tiled exp R={R} {label} "
                                                    f"wg {ls[0]}x{ls[1]}"))
        # Approximate builds: sanity check only, at one filter size, for both variants.
        ref2 = cpu.bilateral(batch, 2)
        for variant in BILATERAL_VARIANTS:
            for mode in BILATERAL_MODES:
                if mode == "exp":
                    continue
                out, _ = run_bilateral(runner, batch, 2, mode=mode, variant=variant)
                r = check(out, ref2, tol=1.0,
                          name=f"bilateral_{variant} {mode} R=2 {label} (sanity only)")
                results.append(r)
    return results


def main() -> None:
    runner = KernelRunner()
    print(f"Device: {runner.device.name}")
    inputs = test_inputs()
    results = (test_gauss(runner, inputs) + test_sobel(runner, inputs)
               + test_bilateral(runner, inputs) + test_pipeline(runner, inputs))
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        sys.exit(1)  # non-zero exit status makes run_all.py stop here


if __name__ == "__main__":
    main()
