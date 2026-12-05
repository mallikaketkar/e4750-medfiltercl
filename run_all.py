"""Reproduce every result in the report: kernels, correctness checks, benchmarks and figures.

Stages are added here as each phase lands.
"""
import subprocess
import sys

STEPS = [
    ["src/device_info.py"],
    ["src/hello_gpu.py"],
    ["src/synthetic.py"],
    ["src/run_kernel.py"],
    ["src/test_kernels.py"],
]


def main() -> None:
    for step in STEPS:
        print(f"\n=== {' '.join(step)} ===", flush=True)
        subprocess.run([sys.executable, *step], check=True)


if __name__ == "__main__":
    main()
