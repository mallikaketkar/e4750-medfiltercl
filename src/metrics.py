"""Quality metrics (PSNR, SSIM, max error) and the bilateral precision test (question 3).

Does native_exp (or -cl-fast-relaxed-math) speed up the bilateral filter enough to justify
its precision loss? For each build mode, filter radius and noise level, this script:

  1. adds Rician noise to the clean synthetic phantom (src/noise.py),
  2. runs the bilateral kernel and times it (median of bench_gpu runs),
  3. scores the output two ways:
       vs exp    max error, PSNR and SSIM against the full-precision exp build: the cost
                 of the approximation itself (exp vs exp gives 0 error, PSNR = inf)
       vs clean  PSNR and SSIM against the noise-free phantom: how well the filter
                 denoised. The "noisy" row is the input before filtering, for scale.

Results go to results/bilateral_precision.csv.

Real SCOPE-MRI slices have no noise-free version, so with --input only the "vs exp"
columns are filled. Note that on a CPU OpenCL device native_exp is usually the same as
exp; the difference shows up on the GPU (run the final table on the T4).

Usage:
    python src/metrics.py                       # synthetic phantom, all modes
    python src/metrics.py --input data/test_batch.npy --runs 5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "bench"))  
# bench/harness.py can be imported


# ---- metrics ----------------------------------------------------------------------------

def _as_batch(a: np.ndarray) -> np.ndarray:
    """Turn a slice (H, W) into a one-slice batch (1, H, W); compute in float64."""
    a = np.asarray(a, dtype=np.float64)
    return a[None] if a.ndim == 2 else a


def max_error(img: np.ndarray, ref: np.ndarray) -> float:
    """Largest absolute pixel difference between img and ref (the worst single pixel)."""
    return float(np.max(np.abs(_as_batch(img) - _as_batch(ref))))


def psnr(img: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB: 10 log10(data_range^2 / MSE).

    Higher is better; every +10 dB means 10x less squared error. Computed over the whole
    slice or batch. data_range = 1 because images are scaled to [0, 1].

    Returns:
        PSNR in dB, or inf if img and ref are identical.
    """
    mse = float(np.mean((_as_batch(img) - _as_batch(ref)) ** 2))  # mean squared error
    if mse == 0.0:  # identical images: PSNR is infinite (log of 1/0)
        return float("inf")
    return 10.0 * np.log10(data_range ** 2 / mse)


def ssim(img: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    """Structural similarity (SSIM), averaged over slices.

    SSIM compares local brightness, contrast and structure in 7x7 windows (scikit-image
    default); 1.0 means identical. Each slice is scored on its own because SSIM is a 2D
    measure, then the scores are averaged.
    """
    img, ref = _as_batch(img), _as_batch(ref)
    return float(np.mean([structural_similarity(r, i, data_range=data_range)
                          for i, r in zip(img, ref)]))


def score(img: np.ndarray, ref: np.ndarray, prefix: str) -> dict:
    """All three metrics of img against ref, as CSV columns named <metric>_<prefix>."""
    return {f"max_err_{prefix}": max_error(img, ref), f"psnr_{prefix}": psnr(img, ref),
            f"ssim_{prefix}": ssim(img, ref)}


# ---- bilateral precision test -----------------------------------------------------------

# fixed CSV columns: harness.append_csv takes its header from the first row 
# every row # must carry every column (the "noisy" rows leave timing and "vs exp" blank)
COLUMNS = ["time", "device", "n", "h", "w", "mode", "R", "noise", "kernel_ms",
           "speedup_vs_exp", "max_err_exp", "psnr_exp", "ssim_exp",
           "max_err_clean", "psnr_clean", "ssim_clean"]


def _tidy(row: dict) -> dict:
    out = {}
    for c in COLUMNS:
        v = row.get(c, "")
        # 6 significant figures, not 6 decimal places: errors like 2e-7 must not round to 0
        out[c] = float(f"{v:.6g}") if isinstance(v, float) and np.isfinite(v) else v
    return out

def precision_table(runner, clean, noisy_by_sigma: dict, radii, runs: int) -> list[dict]:
    """Time and score every bilateral build at every noise level and radius.

    Args:
        runner: a KernelRunner.
        clean: noise-free batch, or None for real data (then only "vs exp" is scored).
        noisy_by_sigma: {noise level: noisy batch} to filter.
        radii: filter radii to test.
        runs: timed runs per measurement (median is reported).

    Returns:
        One CSV row (dict) per (noise level, radius, mode), plus a "noisy" row per noise
        level showing the unfiltered input's scores.
    """
    from filters import BILATERAL_MODES, run_bilateral
    from harness import bench_gpu

    rows = []
    stamp = time.strftime("%Y-%m-%d %H:%M")
    n, h, w = next(iter(noisy_by_sigma.values())).shape
    base = {"time": stamp, "device": runner.device.name, "n": n, "h": h, "w": w}
    for noise, noisy in noisy_by_sigma.items():
        if clean is not None:
            # the unfiltered input, so the filtered rows can be read as an improvement
            rows.append({**base, "mode": "noisy", "R": "", "noise": noise,
                         **score(noisy, clean, "clean")})
        for R in radii:
            # the full-precision output every approximate build is compared with
            ref_exp, _ = run_bilateral(runner, noisy, R, mode="exp")
            for mode in BILATERAL_MODES:
                out, _ = run_bilateral(runner, noisy, R, mode=mode)  # output to score
                # timing: warm-up + `runs` timed launches through the shared harness
                t = bench_gpu(lambda: run_bilateral(runner, noisy, R, mode=mode), runs=runs)
                row = {**base, "mode": mode, "R": R, "noise": noise,
                       "kernel_ms": t["kernel_ms"], **score(out, ref_exp, "exp")}
                if clean is not None:
                    row.update(score(out, clean, "clean"))
                rows.append(row)
                print(f"noise {noise} R={R} {mode:13s} kernel {t['kernel_ms']:8.3f} ms  "
                      f"max err vs exp {row['max_err_exp']:.2e}  "
                      f"PSNR vs exp {row['psnr_exp']:.1f} dB"
                      + (f"  PSNR vs clean {row['psnr_clean']:.2f} dB" if clean is not None else ""))
    # speedup of each mode over the exp build at the same noise level and radius
    exp_ms = {(r["noise"], r["R"]): r["kernel_ms"] for r in rows if r["mode"] == "exp"}
    for r in rows:
        if "kernel_ms" in r:
            r["speedup_vs_exp"] = round(exp_ms[(r["noise"], r["R"])] / r["kernel_ms"], 3)
    return [_tidy(r) for r in rows]


def main() -> None:
    from harness import append_csv
    from noise import add_rician
    from run_kernel import KernelRunner
    from synthetic import make_batch

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, help=".npy batch of real slices (no clean reference)")
    parser.add_argument("--n", type=int, default=8, help="synthetic slices")
    parser.add_argument("--noise", type=float, nargs="+", default=[0.03, 0.05, 0.10])
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2, 4, 7])
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    runner = KernelRunner()
    print(f"Device: {runner.device.name}")
    if args.input:
        # real slices: there is no noise-free version, so there is no "clean" reference
        from load import load_slices

        clean = None
        noisy_by_sigma = {"real": load_slices(args.input)}
    else:
        # synthetic phantom: clean reference, plus one noisy copy per noise level
        clean = make_batch(args.n, 400)
        noisy_by_sigma = {s: add_rician(clean, s, seed=1) for s in args.noise}
    rows = precision_table(runner, clean, noisy_by_sigma, args.radii, args.runs)
    print(f"wrote {append_csv('bilateral_precision', rows)}")


if __name__ == "__main__":
    main()
