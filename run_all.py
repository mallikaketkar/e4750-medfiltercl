"""Reproduce every result in the report: kernels, correctness checks, benchmarks and figures.

    python run_all.py            # full run: 20 GPU runs per measurement (use the T4)
    python run_all.py --quick    # 3 GPU runs, 1 CPU run: checks every step works (laptop)

Correctness comes first: if any kernel fails its 1e-4 check, the run stops before any
benchmark. Every benchmark CSV is rewritten from scratch (old rows are removed first), so
results/ always holds one consistent run on one device.

The real-MRI bilateral metrics need data/test_batch.npy (make it with src/load.py, see the
README); they are skipped with a note if it is missing.
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
REAL_BATCH = REPO / "data" / "test_batch.npy"

SETUP = [
    ["src/device_info.py"],
    ["src/hello_gpu.py"],
    ["src/synthetic.py"],
    ["src/run_kernel.py"],
    ["src/test_kernels.py"],  # exits non-zero on any failed check, which stops the run
]

# (script, args, args added with --quick, CSVs it writes)
BENCHMARKS = [
    ("bench/sweep_sizes.py", ["--plot"], ["--quick"],
     ["sweep_image_size.csv", "sweep_filter_size.csv"]),
    ("bench/sweep_wg.py", ["--plot"], ["--quick"], ["sweep_wg.csv"]),
    ("bench/sweep_pipeline.py", ["--plot"], ["--quick"], ["pipeline.csv"]),
    ("bench/sweep_batch.py", ["--plot"], ["--quick"], ["sweep_batch.csv"]),
    ("src/metrics.py", [], ["--runs", "3"], ["bilateral_precision.csv"]),
]


def run(step: list[str]) -> None:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, *step], check=True, cwd=REPO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce every result in the report.")
    parser.add_argument("--quick", action="store_true", help="few runs per measurement")
    parser.add_argument("--checks-only", action="store_true", help="setup and correctness only")
    args = parser.parse_args()

    for step in SETUP:
        run(step)
    if args.checks_only:
        return

    for script, extra, quick, csvs in BENCHMARKS:
        for name in csvs:
            (RESULTS / name).unlink(missing_ok=True)  # one run per CSV, never mixed devices
        run([script, *extra, *(quick if args.quick else [])])

    if REAL_BATCH.exists():
        run(["src/metrics.py", "--input", str(REAL_BATCH.relative_to(REPO)),
             *(["--runs", "3"] if args.quick else [])])
    else:
        print(f"\nskipped real-MRI bilateral metrics: {REAL_BATCH.relative_to(REPO)} not found "
              "(make it with src/load.py, see README)")
    print("\nrun_all: every step finished")


if __name__ == "__main__":
    main()
