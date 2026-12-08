"""Fused vs unfused pipeline: Gaussian blur (radius R) then Sobel edge strength.

Every approach computes the same edge map, cpu.sobel(cpu.gaussian(x, R)), and is checked
against it (1e-4) before it is timed. On the 16 x 400 x 400 synthetic batch (5% Rician
noise), at filter sizes 3, 5, 9 and 15, with 16 x 16 work-groups:

  fused            one kernel; the blurred image lives only in local memory
  unfused_naive    gauss_naive  -> sobel_naive   (blurred image in a GPU buffer)
  unfused_const    gauss_const  -> sobel_const
  unfused_tiled    gauss_tiled  -> sobel_tiled
  unfused_sep      gauss_sep (2 passes) -> sobel_tiled: the best separate kernels
  roundtrip_sep    as unfused_sep, but the blurred image is copied to the host and back
                   in between (what a host program that chains filter calls would do)
  cpu              SciPy Gaussian then SciPy Sobel, single-threaded

kernel_ms is the sum of all launches; total_ms adds every host <-> device copy.

Output: results/pipeline.csv, and with --plot results/pipeline_kernel.png and
results/pipeline_total.png.

Usage:
    python bench/sweep_pipeline.py --plot
    python bench/sweep_pipeline.py --quick --plot      # 3 GPU runs, 1 CPU run
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "bench"))

import cpu_baselines as cpu  # noqa: E402
from check import check  # noqa: E402
from harness import RESULTS, append_csv, bench_cpu, bench_gpu  # noqa: E402
from noise import add_rician  # noqa: E402
from pipeline import run_fused, run_roundtrip, run_unfused  # noqa: E402
from run_kernel import KernelRunner  # noqa: E402
from synthetic import make_batch  # noqa: E402
from sweep_sizes import plot  # noqa: E402  (same line-chart style as the size sweeps)
from weights import FILTER_SIZES, radius  # noqa: E402

LOCAL_SIZE = (16, 16)
NOISE = 0.05

# approach -> call(runner, batch, R) returning (edges, Timing)
APPROACHES = {
    "fused": lambda r, b, R: run_fused(r, b, R, LOCAL_SIZE),
    "unfused_naive": lambda r, b, R: run_unfused(r, b, R, "naive", "naive", LOCAL_SIZE),
    "unfused_const": lambda r, b, R: run_unfused(r, b, R, "const", "const", LOCAL_SIZE),
    "unfused_tiled": lambda r, b, R: run_unfused(r, b, R, "tiled", "tiled", LOCAL_SIZE),
    "unfused_sep": lambda r, b, R: run_unfused(r, b, R, "sep", "tiled", LOCAL_SIZE),
    "roundtrip_sep": lambda r, b, R: run_roundtrip(r, b, R, "sep", "tiled", LOCAL_SIZE),
}

COLUMNS = ["time", "device", "cpu", "variant", "filter", "n", "h", "w", "wg", "max_err",
           "h2d_ms", "kernel_ms", "kernel_min_ms", "kernel_spread_ms", "d2h_ms", "total_ms",
           "cpu_ms", "speedup_kernel", "speedup_total", "speedup_total_vs_unfused_sep", "runs"]


def measure(runner, batch, gpu_runs: int, cpu_runs: int, stamp: str) -> list[dict]:
    """Check, then time, every approach at every filter size."""
    n, h, w = batch.shape
    rows = []
    for fsize in FILTER_SIZES:
        R = radius(fsize)
        ref = cpu.sobel(cpu.gaussian(batch, R))
        c = bench_cpu(lambda: cpu.sobel(cpu.gaussian(batch, R)), runs=cpu_runs)
        group = []
        for name, fn in APPROACHES.items():
            result = check(fn(runner, batch, R)[0], ref, name=f"{name} filter {fsize}",
                           verbose=False)
            if not result.passed:
                raise SystemExit(f"FAIL {result}")  # never time a wrong answer
            meta = {"time": stamp, "device": runner.device.name, "cpu": c["cpu"],
                    "variant": name, "filter": fsize, "n": n, "h": h, "w": w,
                    "wg": f"{LOCAL_SIZE[0]}x{LOCAL_SIZE[1]}", "max_err": f"{result.max_err:.2e}"}
            row = bench_gpu(lambda: fn(runner, batch, R), meta, runs=gpu_runs)
            row.update(cpu_ms=c["cpu_ms"], speedup_kernel=round(c["cpu_ms"] / row["kernel_ms"], 2),
                       speedup_total=round(c["cpu_ms"] / row["total_ms"], 2))
            group.append(row)
        base = next(r["total_ms"] for r in group if r["variant"] == "unfused_sep")
        for row in group:
            row["speedup_total_vs_unfused_sep"] = round(base / row["total_ms"], 3)
            rows.append({k: row.get(k, "") for k in COLUMNS})
            print(f"filter {fsize:2d} {row['variant']:14s} kernel {row['kernel_ms']:8.3f} ms  "
                  f"total {row['total_ms']:8.3f} ms  (CPU {c['cpu_ms']:7.1f} ms, "
                  f"max err {row['max_err']})")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu-runs", type=int, default=20)
    parser.add_argument("--cpu-runs", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="3 GPU runs, 1 CPU run")
    parser.add_argument("--plot", action="store_true", help="save PNG plots to results/")
    args = parser.parse_args()
    gpu_runs, cpu_runs = (3, 1) if args.quick else (args.gpu_runs, args.cpu_runs)

    runner = KernelRunner()
    print(f"Device: {runner.device.name}  (GPU runs {gpu_runs}, CPU runs {cpu_runs})")
    batch = add_rician(make_batch(16, 400), NOISE, seed=1)
    rows = measure(runner, batch, gpu_runs, cpu_runs, time.strftime("%Y-%m-%d %H:%M"))
    print(f"wrote {append_csv('pipeline', rows)}")
    if args.plot:
        plot(rows, "filter", "kernel_ms", "filter size (pixels per side)",
             "kernel time (ms, median, all launches)",
             "Gaussian + Sobel pipeline: kernel time, 16 x 400 x 400 batch",
             RESULTS / "pipeline_kernel.png", logy=True)
        plot(rows, "filter", "total_ms", "filter size (pixels per side)",
             "total time (ms, median, incl. copies)",
             "Gaussian + Sobel pipeline: total time incl. host <-> GPU copies",
             RESULTS / "pipeline_total.png", logy=True)


if __name__ == "__main__":
    main()
