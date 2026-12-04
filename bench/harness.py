"""Benchmark harness: one warm-up run, then N timed runs (default 20), medians to CSV.

Every experiment in the project goes through here, so all numbers are measured the same way:

  * GPU: `bench_gpu` takes a zero-argument function returning (output, Timing) - normally a
    lambda around KernelRunner.run or run_two_pass - and records the median host->device,
    kernel, device->host and total times from OpenCL profiling events, plus the minimum
    kernel time and the spread (max - min) so noisy runs are visible.
  * CPU: `bench_cpu` times a zero-argument function with a wall clock (time.perf_counter),
    for the SciPy / OpenCV references the speedups are measured against.

Each call returns one row (a dict) of results merged with the caller's metadata (variant,
filter size, work-group size, image size...). `append_csv` adds rows to a CSV in results/,
writing the header on first use, so sweeps can be run piece by piece.

Example (python bench/harness.py runs this on the naive Gaussian):
    row = bench_gpu(lambda: runner.run("kernels/gauss_naive.cl", "gauss_naive", batch,
                                       buffers=[w], scalars=[np.int32(R)], local_size=(16, 16)),
                    meta={"variant": "naive", "filter": 5, "wg": "16x16"})
"""
from __future__ import annotations

import csv
import platform
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
RUNS = 20


def _summary(values: list[float]) -> tuple[float, float, float]:
    return statistics.median(values), min(values), max(values) - min(values)


def bench_gpu(fn, meta: dict | None = None, runs: int = RUNS, warmup: int = 1) -> dict:
    """Time a GPU call: `fn()` must return (output, Timing). Returns one result row."""
    for _ in range(warmup):
        fn()
    timings = [fn()[1] for _ in range(runs)]
    row = dict(meta or {})
    for field in ("h2d_ms", "kernel_ms", "d2h_ms", "total_ms"):
        med, lo, spread = _summary([t.as_dict()[field] for t in timings])
        row[field] = round(med, 5)
        if field == "kernel_ms":
            row["kernel_min_ms"] = round(lo, 5)
            row["kernel_spread_ms"] = round(spread, 5)
    row["runs"] = runs
    return row


def bench_cpu(fn, meta: dict | None = None, runs: int = RUNS, warmup: int = 1) -> dict:
    """Time a CPU call with a wall clock. Returns one result row with cpu_ms (median)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    med, lo, spread = _summary(times)
    row = dict(meta or {})
    row.update({"cpu_ms": round(med, 5), "cpu_min_ms": round(lo, 5),
                "cpu_spread_ms": round(spread, 5), "runs": runs,
                "cpu": platform.processor() or platform.machine()})
    return row


def append_csv(name: str, rows: list[dict]) -> Path:
    """Append rows to results/<name>.csv; the header comes from the first row written."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    new = not path.exists()
    fields = list(rows[0].keys())
    if not new:
        with open(path, newline="") as f:
            fields = next(csv.reader(f))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    return path


def main() -> None:
    """Smoke run: naive Gaussian vs SciPy on a synthetic 16 x 400 x 400 batch."""
    import numpy as np
    from scipy import ndimage

    sys.path.insert(0, str(REPO / "src"))
    from run_kernel import KernelRunner
    from synthetic import make_batch
    from weights import FILTER_SIZES, gaussian_2d, radius

    runner = KernelRunner()
    batch = make_batch(16, 400)
    n, h, w_ = batch.shape
    stamp = time.strftime("%Y-%m-%d %H:%M")
    rows = []
    for size in FILTER_SIZES:
        R = radius(size)
        w = gaussian_2d(R)
        meta = {"time": stamp, "device": runner.device.name, "variant": "naive",
                "filter": size, "wg": "16x16", "n": n, "h": h, "w": w_}
        gpu = bench_gpu(lambda: runner.run("kernels/gauss_naive.cl", "gauss_naive", batch,
                                           buffers=[w], scalars=[np.int32(R)],
                                           local_size=(16, 16)), meta)
        cpu = bench_cpu(lambda: [ndimage.convolve(s, w, mode="nearest") for s in batch], runs=5)
        gpu["cpu_ms"] = cpu["cpu_ms"]
        gpu["speedup_kernel"] = round(cpu["cpu_ms"] / gpu["kernel_ms"], 2) if gpu["kernel_ms"] else ""
        gpu["speedup_total"] = round(cpu["cpu_ms"] / gpu["total_ms"], 2) if gpu["total_ms"] else ""
        rows.append(gpu)
        print(f"size {size:2d}: kernel {gpu['kernel_ms']:.3f} ms, total {gpu['total_ms']:.3f} ms, "
              f"SciPy {cpu['cpu_ms']:.1f} ms")
    print(f"wrote {append_csv('harness_smoke', rows)}")


if __name__ == "__main__":
    main()
