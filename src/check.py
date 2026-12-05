"""Correctness checker: every kernel test compares GPU output to its CPU reference here.

A kernel passes if the largest absolute difference from the reference is at most tol
(default 1e-4). Exact equality is not expected: the GPU sums in float32 and in a different
order, and may use fused multiply-add, so small rounding differences are normal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOL = 1e-4  
# default tolerance: far above float32 rounding (~1e-7), far below a real bug


@dataclass
class CheckResult:
    """Outcome of one comparison: error statistics and the tolerance they were judged by."""

    name: str        # label printed with the result, e.g. "sobel_naive 400x400 wg 16x16"
    max_err: float   # largest absolute difference over all pixels
    mean_err: float  # average absolute difference
    tol: float       # tolerance the max error is compared with

    @property
    def passed(self) -> bool:
        """True if the largest error is within the tolerance."""
        return self.max_err <= self.tol

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (f"[{status}] {self.name}: max err {self.max_err:.2e}, "
                f"mean err {self.mean_err:.2e} (tol {self.tol:.0e})")


def check(gpu_out: np.ndarray, ref: np.ndarray, tol: float = TOL, name: str = "",
          verbose: bool = True) -> CheckResult:
    """Compare a GPU result with its CPU reference.

    Args:
        gpu_out: output of the GPU kernel.
        ref: output of the CPU reference, same shape.
        tol: largest allowed absolute difference.
        name: label for the printed result.
        verbose: print the result line ([PASS] or [FAIL]).

    Returns:
        CheckResult with the max and mean error and pass/fail.
    """
    # compare in float64 so the comparison itself adds no rounding error
    gpu_out = np.asarray(gpu_out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if gpu_out.shape != ref.shape:
        raise ValueError(f"{name}: shape {gpu_out.shape} does not match reference {ref.shape}")
    if not np.all(np.isfinite(gpu_out)):
        # NaN or inf in the output always fails (NaN would otherwise slip through max())
        result = CheckResult(name, float("inf"), float("inf"), tol)
    else:
        err = np.abs(gpu_out - ref)  # per-pixel absolute error
        result = CheckResult(name, float(err.max()), float(err.mean()), tol)
    if verbose:
        print(result)
    return result


if __name__ == "__main__":
    # test: the checker itself must pass small errors and fail large or NaN ones.
    a = np.random.default_rng(0).random((4, 8, 8)).astype(np.float32)
    assert check(a + 5e-5, a, name="within tolerance").passed
    assert not check(a + 2e-4, a, name="outside tolerance (should fail)").passed
    assert not check(np.full_like(a, np.nan), a, name="NaN output (should fail)").passed
    print("check: OK")
