"""Image-size and filter-size sweeps for the Gaussian, Sobel and bilateral kernels.

Every number goes through bench/harness.py (1 warm-up, then median of N runs):

  image sweep   one synthetic phantom slice at 256^2, 512^2, 1024^2 and 2048^2, filter
                size 5 (R = 2). Shows when the GPU starts to pay off and how transfer
                time grows with the image.
  filter sweep  the 16 x 400 x 400 synthetic batch at filter sizes 3, 5, 9, 15. Sobel is
                always 3 x 3, so only the Gaussian and bilateral kernels are in this sweep.

Each GPU row is paired with its CPU baseline (SciPy Gaussian / Sobel, single-threaded
OpenCV bilateral) and gets two speedups: kernel only (cpu_ms / kernel_ms) and end to end
(cpu_ms / total_ms, which includes the host <-> device copies).
Inputs get 5% Rician noise so the bilateral filter sees realistic data.

Output: results/sweep_image_size.csv, results/sweep_filter_size.csv, and with --plot one
PNG per filter kind next to them (e.g. sweep_image_size_bilateral.png), so no chart has
more lines than the palette has distinct colours.

Add a kernel by adding an entry to GPU_VARIANTS.

Usage:
    python bench/sweep_sizes.py                    # both sweeps, 20 GPU runs, 5 CPU runs
    python bench/sweep_sizes.py --quick --plot     # 3 GPU runs, 1 CPU run: laptop check
    python bench/sweep_sizes.py --sweep filter
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# make src/ and bench/ importable however the script is launched
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "bench"))

import cpu_baselines as cpu  # noqa: E402
from filters import run_bilateral, run_gauss, run_sobel  # noqa: E402
from harness import RESULTS, append_csv, bench_cpu, bench_gpu  # noqa: E402
from noise import add_rician  # noqa: E402
from run_kernel import KernelRunner  # noqa: E402
from synthetic import SWEEP_SIZES, make_batch, size_series  # noqa: E402
from weights import FILTER_SIZES, gaussian_2d, radius  # noqa: E402

LOCAL_SIZE = (16, 16)    # work-group size for every kernel (256 work-items: the T4's limit)
IMAGE_SWEEP_FILTER = 5   # filter size used in the image-size sweep
NOISE = 0.05             # rician noise level added to every input


def _gauss_naive(runner, img, R):
    """Naive Gaussian, launched with the shared weights."""
    return runner.run("kernels/gauss_naive.cl", "gauss_naive", img, buffers=[gaussian_2d(R)],
                      scalars=[np.int32(R)], local_size=LOCAL_SIZE)


# GPU variant name -> (filter kind, "uses filter size?"", GPU call(runner, image, R))
# "uses filter size?" is False for Sobel, which is always 3x3
GPU_VARIANTS = {
    "gauss_naive": ("gaussian", True, _gauss_naive),
    "gauss_const": ("gaussian", True, lambda r, img, R: run_gauss(r, img, R, "const", LOCAL_SIZE)),
    "gauss_tiled": ("gaussian", True, lambda r, img, R: run_gauss(r, img, R, "tiled", LOCAL_SIZE)),
    "gauss_sep": ("gaussian", True, lambda r, img, R: run_gauss(r, img, R, "sep", LOCAL_SIZE)),
    "sobel_naive": ("sobel", False, lambda r, img, R: run_sobel(r, img, "naive", LOCAL_SIZE)),
    "sobel_const": ("sobel", False, lambda r, img, R: run_sobel(r, img, "const", LOCAL_SIZE)),
    "sobel_tiled": ("sobel", False, lambda r, img, R: run_sobel(r, img, "tiled", LOCAL_SIZE)),
    "bilateral_exp": ("bilateral", True,
                      lambda r, img, R: run_bilateral(r, img, R, mode="exp", local_size=LOCAL_SIZE)),
    "bilateral_native_exp": ("bilateral", True,
                             lambda r, img, R: run_bilateral(r, img, R, mode="native_exp",
                                                             local_size=LOCAL_SIZE)),
    # tiled bilateral, alone and combined with native_exp, to see whether the two gains add up
    "bilateral_tiled": ("bilateral", True,
                        lambda r, img, R: run_bilateral(r, img, R, mode="exp",
                                                        local_size=LOCAL_SIZE, variant="tiled")),
    "bilateral_tiled_native_exp": ("bilateral", True,
                                   lambda r, img, R: run_bilateral(r, img, R, mode="native_exp",
                                                                   local_size=LOCAL_SIZE,
                                                                   variant="tiled")),
}

# filter kind -> (CPU baseline name, CPU call(image, R))
# each GPU variant is compared with the CPU baseline of its kind
CPU_BASELINES = {
    "gaussian": ("scipy_gaussian", lambda img, R: cpu.gaussian(img, R)),
    "sobel": ("scipy_sobel", lambda img, R: cpu.sobel(img)),
    "bilateral": ("opencv_bilateral_1thread", lambda img, R: cpu.bilateral_opencv(img, R)),
}

# fixed CSV column order so every row has every column 
# append_csv takes its header from the first row it writes
COLUMNS = ["time", "device", "cpu", "sweep", "kind", "variant", "filter", "n", "h", "w", "wg",
           "h2d_ms", "kernel_ms", "kernel_min_ms", "kernel_spread_ms", "d2h_ms", "total_ms",
           "cpu_baseline", "cpu_ms", "speedup_kernel", "speedup_total", "runs"]


def measure(runner, sweep, image, filter_size, variants, gpu_runs, cpu_runs, stamp) -> list[dict]:
    """Time every variant on one image at one filter size, with its CPU baseline.

    Args:
        runner: a KernelRunner.
        sweep: "image" or "filter", recorded in the CSV.
        image: (N, H, W) batch to filter.
        filter_size: filter size (3, 5, 9 or 15).
        variants: names from GPU_VARIANTS to time.
        gpu_runs, cpu_runs: timed runs per measurement (medians are reported).
        stamp: timestamp shared by every row of this run.

    Returns:
        One CSV row (dict) per variant.
    """
    n, h, w = image.shape
    R = radius(filter_size)
    cpu_cache = {}  # time each CPU baseline once per image, not once per GPU variant
    rows = []
    for name in variants:
        kind, sized, fn = GPU_VARIANTS[name]
        fsize = filter_size if sized else 3  # Sobel is always 3x3
        if kind not in cpu_cache:
            base, cfn = CPU_BASELINES[kind]
            c = bench_cpu(lambda: cfn(image, R), runs=cpu_runs)
            cpu_cache[kind] = (base, c["cpu_ms"], c["cpu"])
        base, cpu_ms, cpu_name = cpu_cache[kind]
        meta = {"time": stamp, "device": runner.device.name, "cpu": cpu_name, "sweep": sweep,
                "kind": kind, "variant": name, "filter": fsize, "n": n, "h": h, "w": w,
                "wg": f"{LOCAL_SIZE[0]}x{LOCAL_SIZE[1]}"}
        row = bench_gpu(lambda: fn(runner, image, R), meta, runs=gpu_runs)
        # speedup_kernel ignores copies; speedup_total includes host <-> device transfers
        row.update(cpu_baseline=base, cpu_ms=cpu_ms,
                   speedup_kernel=round(cpu_ms / row["kernel_ms"], 2) if row["kernel_ms"] else "",
                   speedup_total=round(cpu_ms / row["total_ms"], 2) if row["total_ms"] else "")
        rows.append({c: row.get(c, "") for c in COLUMNS})
        print(f"{sweep:6s} {w:5d}x{h:<5d} n={n:<3d} filter {fsize:2d} {name:26s} "
              f"kernel {row['kernel_ms']:9.3f} ms  total {row['total_ms']:9.3f} ms  "
              f"{base} {cpu_ms:9.1f} ms  speedup {row['speedup_kernel']}x kernel, "
              f"{row['speedup_total']}x total")
    return rows


def image_sweep(runner, gpu_runs, cpu_runs, stamp) -> list[dict]:
    """All variants on one phantom slice at each size in SWEEP_SIZES (256^2 to 2048^2)."""
    rows = []
    for size, img in size_series(SWEEP_SIZES).items():
        noisy = add_rician(img, NOISE, seed=1)[None]  # [None] makes it a 1-slice batch
        rows += measure(runner, "image", noisy, IMAGE_SWEEP_FILTER, list(GPU_VARIANTS),
                        gpu_runs, cpu_runs, stamp)
    return rows


def filter_sweep(runner, gpu_runs, cpu_runs, stamp) -> list[dict]:
    """Gaussian and bilateral variants on the 16 x 400 x 400 batch at each filter size."""
    batch = add_rician(make_batch(16, 400), NOISE, seed=1)
    # Sobel has no filter size, so only the variants that use one are swept
    sized = [v for v, (_, uses_size, _) in GPU_VARIANTS.items() if uses_size]
    rows = []
    for fsize in FILTER_SIZES:
        rows += measure(runner, "filter", batch, fsize, sized, gpu_runs, cpu_runs, stamp)
    return rows


# ---- plots ------------------------------------------------------------------------------

# default categorical palette (fixed order) plus a marker per series
# so identity never relies on colour alone
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def plot(rows: list[dict], x: str, y: str, xlabel: str, ylabel: str, title: str,
         path: Path, logx: bool = False, logy: bool = False) -> None:
    """Line chart of column y against column x, one line per variant, saved as a PNG."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file where no display is needed (works over SSH on the VM)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    for i, v in enumerate(variants):
        pts = sorted((float(r[x]), float(r[y])) for r in rows if r["variant"] == v and r[y] != "")
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SERIES_COLORS[i % len(SERIES_COLORS)], marker=MARKERS[i % len(MARKERS)],
                linewidth=2, markersize=6, label=v)
    if logx:
        ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    if y.startswith("speedup"):
        ax.axhline(1.0, color="#9c9c9c", linewidth=1, linestyle="--")  # GPU = CPU
        ax.annotate("same speed as CPU", xy=(0.01, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", fontsize=7, color="#6b6b6b")
    xs_all = sorted({float(r[x]) for r in rows})
    ax.set_xticks(xs_all)
    ax.set_xticklabels([f"{int(v)}" for v in xs_all])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def plot_by_kind(rows: list[dict], x: str, y: str, xlabel: str, ylabel: str, title: str,
                 stem: str, **kwargs) -> None:
    """One chart per filter kind (Gaussian, Sobel, bilateral), saved as <stem>_<kind>.png.

    With every variant on one chart there would be more lines than distinct colours and
    markers, so two lines could look identical. One chart per kind keeps each to 4 lines.
    """
    for kind in dict.fromkeys(r["kind"] for r in rows):  # kinds in the order they appear
        kind_rows = [r for r in rows if r["kind"] == kind]
        fsize = kind_rows[0]["filter"]  # same for every row of a kind in the image sweep
        plot(kind_rows, x, y, xlabel, ylabel, title.format(kind=kind.capitalize(), f=fsize),
             RESULTS / f"{stem}_{kind}.png", **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", choices=["image", "filter", "both"], default="both")
    parser.add_argument("--gpu-runs", type=int, default=20)
    parser.add_argument("--cpu-runs", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="3 GPU runs and 1 CPU run")
    parser.add_argument("--plot", action="store_true", help="save PNG plots to results/")
    args = parser.parse_args()
    gpu_runs, cpu_runs = (3, 1) if args.quick else (args.gpu_runs, args.cpu_runs)

    cpu.single_thread()  # OpenCV on one thread, like SciPy, so CPU baselines are comparable
    runner = KernelRunner()
    print(f"Device: {runner.device.name}  (GPU runs {gpu_runs}, CPU runs {cpu_runs})")
    stamp = time.strftime("%Y-%m-%d %H:%M")

    if args.sweep in ("image", "both"):
        rows = image_sweep(runner, gpu_runs, cpu_runs, stamp)
        print(f"wrote {append_csv('sweep_image_size', rows)}")
        if args.plot:
            plot_by_kind(rows, "w", "speedup_kernel", "image size (pixels per side)",
                         "speedup over CPU (kernel only)",
                         "{kind}: speedup vs image size ({f}x{f} filter)",
                         "sweep_image_size", logx=True, logy=True)
    if args.sweep in ("filter", "both"):
        rows = filter_sweep(runner, gpu_runs, cpu_runs, stamp)
        print(f"wrote {append_csv('sweep_filter_size', rows)}")
        if args.plot:
            plot_by_kind(rows, "filter", "kernel_ms", "filter size (pixels per side)",
                         "kernel time (ms, median)",
                         "{kind}: kernel time vs filter size, 16 x 400 x 400 batch",
                         "sweep_filter_size", logy=True)


if __name__ == "__main__":
    main()
