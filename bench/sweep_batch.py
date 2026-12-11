"""Batching experiment: does sending many slices per GPU call spread out the copy cost?

A shoulder MRI series has about 20-30 axial slices. They can be sent to the GPU one per
call or many per call (the kernels already take an (N, H, W) batch). This times each
kernel with 1, 4, 16 and 29 slices per call on 400 x 400 slices and reports the cost
PER SLICE, so the batch sizes can be compared directly.

Two kinds of time are recorded for every call:
  device times  h2d_ms, kernel_ms, d2h_ms, total_ms from OpenCL profiling events (the
                time the GPU and the PCIe bus are busy), as in every other benchmark
  wall_ms       wall-clock time of the whole call from the host, measured with the same
                timer as the CPU baselines. It also includes what the events miss: Python
                and driver overhead, buffer allocation and launch latency, which is paid
                once per call however many slices the call carries.

Copying N slices still moves N times the bytes, so batching cannot shrink the copy time
itself; what it can remove is the fixed cost paid once per call. Comparing the per-slice
device time with the per-slice wall time shows which of the two dominates.

Every batch is checked against its CPU reference (1e-4) before it is timed.

Output: results/sweep_batch.csv, and with --plot results/sweep_batch_wall.png and
results/sweep_batch_device.png.

Usage:
    python bench/sweep_batch.py --plot              # filter 5, 20 GPU runs
    python bench/sweep_batch.py --quick --plot      # 3 runs: laptop check
    python bench/sweep_batch.py --filter 9
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "bench"))

import cpu_baselines as cpu  # noqa: E402
from check import check  # noqa: E402
from filters import run_bilateral, run_gauss, run_sobel  # noqa: E402
from harness import RESULTS, append_csv, bench_cpu, bench_gpu  # noqa: E402
from noise import add_rician  # noqa: E402
from pipeline import run_fused  # noqa: E402
from run_kernel import KernelRunner  # noqa: E402
from synthetic import make_batch  # noqa: E402
from weights import radius  # noqa: E402

BATCH_SIZES = (1, 4, 16, 29)  # slices per GPU call; 29 is about one full axial series
SLICE_SIZE = 400              # slices are resized to 400 x 400, as for SCOPE-MRI
LOCAL_SIZE = (16, 16)         # work-group size for every kernel (256 work-items)
NOISE = 0.05                  # Rician noise level added to every input

# kernel name -> (GPU call(runner, batch, R), CPU reference(batch, R)). One fast kernel of
# each kind (the separable Gaussian, the tiled Sobel and bilateral) plus the fused pipeline.
KERNELS = {
    "gauss_sep": (lambda r, b, R: run_gauss(r, b, R, "sep", LOCAL_SIZE),
                  lambda b, R: cpu.gaussian(b, R)),
    "sobel_tiled": (lambda r, b, R: run_sobel(r, b, "tiled", LOCAL_SIZE),
                    lambda b, R: cpu.sobel(b)),
    "bilateral_tiled": (lambda r, b, R: run_bilateral(r, b, R, local_size=LOCAL_SIZE,
                                                      variant="tiled"),
                        lambda b, R: cpu.bilateral(b, R)),
    "pipeline_fused": (lambda r, b, R: run_fused(r, b, R, LOCAL_SIZE),
                       lambda b, R: cpu.sobel(cpu.gaussian(b, R))),
}

# Fixed CSV column order, so every row has every column.
COLUMNS = ["time", "device", "variant", "filter", "n", "h", "w", "wg", "max_err",
           "h2d_ms", "kernel_ms", "kernel_min_ms", "kernel_spread_ms", "d2h_ms", "total_ms",
           "wall_ms", "total_per_slice_ms", "wall_per_slice_ms", "copy_share",
           "speedup_per_slice_vs_1", "runs"]


def sweep(runner, slices, filter_size: int, runs: int, stamp: str) -> list[dict]:
    """Check, then time, every kernel at every batch size.

    Args:
        runner: a KernelRunner.
        slices: (N, H, W) stack with at least max(BATCH_SIZES) slices.
        filter_size: Gaussian / bilateral filter size (Sobel is always 3 x 3).
        runs: timed runs per measurement (medians are reported).
        stamp: timestamp shared by every row of this run.

    Returns:
        One CSV row (dict) per (kernel, batch size).
    """
    R = radius(filter_size)
    rows = []
    for name, (gpu_fn, cpu_fn) in KERNELS.items():
        group = []
        for n in BATCH_SIZES:
            batch = slices[:n]  # the first n slices, sent in ONE call
            _, h, w = batch.shape
            # correctness first: never time a wrong answer
            result = check(gpu_fn(runner, batch, R)[0], cpu_fn(batch, R),
                           name=f"{name} n={n}", verbose=False)
            if not result.passed:
                raise SystemExit(f"FAIL {result}")
            meta = {"time": stamp, "device": runner.device.name, "variant": name,
                    "filter": 3 if name == "sobel_tiled" else filter_size, "n": n, "h": h,
                    "w": w, "wg": f"{LOCAL_SIZE[0]}x{LOCAL_SIZE[1]}",
                    "max_err": f"{result.max_err:.2e}"}
            # device times from OpenCL events (same harness as every other benchmark)
            row = bench_gpu(lambda: gpu_fn(runner, batch, R), meta, runs=runs)
            # wall-clock time of the whole call, including host-side overhead per call
            row["wall_ms"] = bench_cpu(lambda: gpu_fn(runner, batch, R), runs=runs)["cpu_ms"]
            # per-slice costs, so different batch sizes can be compared directly
            row["total_per_slice_ms"] = round(row["total_ms"] / n, 5)
            row["wall_per_slice_ms"] = round(row["wall_ms"] / n, 5)
            # fraction of the device time spent copying (host -> GPU and back)
            row["copy_share"] = round((row["h2d_ms"] + row["d2h_ms"]) / row["total_ms"], 3)
            group.append(row)
        # how much cheaper each slice is than when it is sent on its own (n = 1)
        single = group[0]["wall_per_slice_ms"]
        for row in group:
            row["speedup_per_slice_vs_1"] = round(single / row["wall_per_slice_ms"], 3)
            rows.append({c: row.get(c, "") for c in COLUMNS})
            print(f"{name:16s} n={row['n']:2d}  per slice: device {row['total_per_slice_ms']:7.3f} ms"
                  f"  wall {row['wall_per_slice_ms']:7.3f} ms  (copies {row['copy_share']:.0%} of "
                  f"device time, {row['speedup_per_slice_vs_1']}x vs 1 slice per call)")
    return rows


def main() -> None:
    from sweep_sizes import plot  # same line-chart style as the other sweeps

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--filter", type=int, default=5, help="filter size (odd)")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="3 GPU runs")
    parser.add_argument("--plot", action="store_true", help="save PNG plots to results/")
    args = parser.parse_args()
    runs = 3 if args.quick else args.runs

    runner = KernelRunner()
    print(f"Device: {runner.device.name}  (runs {runs}, filter {args.filter})")
    slices = add_rician(make_batch(max(BATCH_SIZES), SLICE_SIZE), NOISE, seed=1)
    rows = sweep(runner, slices, args.filter, runs, time.strftime("%Y-%m-%d %H:%M"))
    print(f"wrote {append_csv('sweep_batch', rows)}")
    if args.plot:
        plot(rows, "n", "wall_per_slice_ms", "slices per GPU call",
             "wall-clock time per slice (ms, median)",
             f"Batching: wall-clock cost per slice, {SLICE_SIZE} x {SLICE_SIZE} slices",
             RESULTS / "sweep_batch_wall.png", logx=True, logy=True)
        plot(rows, "n", "total_per_slice_ms", "slices per GPU call",
             "device time per slice (ms, median, incl. copies)",
             f"Batching: device time per slice (events), {SLICE_SIZE} x {SLICE_SIZE} slices",
             RESULTS / "sweep_batch_device.png", logx=True, logy=True)


if __name__ == "__main__":
    main()
