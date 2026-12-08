"""Work-group size sweep: kernel time for every Gaussian variant (and the fused pipeline)
at every work-group shape, drawn as one heatmap per kernel.

Each kernel runs on the 16 x 400 x 400 synthetic batch (5% Rician noise) at one filter size
(default 9 x 9), at every work-group shape LX x LY with LX in 4..128 and LY in 1..32.
Timing goes through bench/harness.py (1 warm-up, median of 20 runs).

Some shapes cannot run: the T4 allows at most 1024 work-items per group, and each kernel
has its own, often lower, limit (256 for these kernels on the T4, set by register use).
KernelRunner rejects those before launch; they are recorded with valid = False and the
reason, and drawn as grey cells, so the heatmap also shows where each kernel's limit is.

Output: results/sweep_wg.csv and results/sweep_wg.png (with --plot).

Usage:
    python bench/sweep_wg.py --plot             # filter 9, 20 GPU runs
    python bench/sweep_wg.py --quick --plot     # 3 GPU runs: laptop check
    python bench/sweep_wg.py --filter 15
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

from filters import GAUSS_VARIANTS, run_gauss  # noqa: E402
from harness import RESULTS, append_csv, bench_gpu  # noqa: E402
from noise import add_rician  # noqa: E402
from pipeline import run_fused  # noqa: E402
from run_kernel import KernelRunner  # noqa: E402
from synthetic import make_batch  # noqa: E402
from weights import radius  # noqa: E402

LX_VALUES = (4, 8, 16, 32, 64, 128)  # work-group width (x, along image rows: coalesced reads)
LY_VALUES = (1, 2, 4, 8, 16, 32)     # work-group height
NOISE = 0.05

# kernel name -> call(runner, batch, R, local_size) returning (output, Timing)
KERNELS = {f"gauss_{v}": (lambda v: lambda r, b, R, ls: run_gauss(r, b, R, v, ls))(v)
           for v in GAUSS_VARIANTS}
KERNELS["pipeline_fused"] = lambda r, b, R, ls: run_fused(r, b, R, ls)

COLUMNS = ["time", "device", "variant", "filter", "n", "h", "w", "lx", "ly", "wg_items",
           "valid", "reason", "h2d_ms", "kernel_ms", "kernel_min_ms", "kernel_spread_ms",
           "d2h_ms", "total_ms", "runs"]


def sweep(runner, batch, filter_size: int, runs: int, stamp: str) -> list[dict]:
    """Time every kernel at every work-group shape. Invalid shapes get valid = False."""
    n, h, w = batch.shape
    R = radius(filter_size)
    rows = []
    for name, fn in KERNELS.items():
        for ly in LY_VALUES:
            for lx in LX_VALUES:
                meta = {"time": stamp, "device": runner.device.name, "variant": name,
                        "filter": filter_size, "n": n, "h": h, "w": w, "lx": lx, "ly": ly,
                        "wg_items": lx * ly}
                try:
                    row = bench_gpu(lambda: fn(runner, batch, R, (lx, ly)), meta, runs=runs)
                    row.update(valid=True, reason="")
                    note = f"kernel {row['kernel_ms']:8.3f} ms"
                except ValueError as e:  # rejected by KernelRunner: too many work-items, tile too big
                    row = dict(meta, valid=False, reason=str(e))
                    note = f"invalid ({e})"
                rows.append({c: row.get(c, "") for c in COLUMNS})
                print(f"{name:15s} wg {lx:3d} x {ly:<2d} ({lx * ly:4d} items)  {note}")
    return rows


# ---- plot -------------------------------------------------------------------------------

# One-hue sequential blue ramp (light = slow, dark = fast); grey marks shapes that cannot run.
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INVALID = "#efefef"
TEXT, MUTED = "#1f1f1f", "#6b6b6b"


def plot(rows: list[dict], path: Path) -> None:
    """One heatmap per kernel: colour = speed relative to that kernel's best shape."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    cmap.set_bad(INVALID)
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    fig, axes = plt.subplots(1, len(variants), figsize=(3.1 * len(variants), 3.6), dpi=150,
                             sharey=True)
    for ax, v in zip(np.atleast_1d(axes), variants):
        ms = np.full((len(LY_VALUES), len(LX_VALUES)), np.nan)
        for r in rows:
            if r["variant"] == v and r["valid"] in (True, "True"):
                ms[LY_VALUES.index(int(r["ly"])), LX_VALUES.index(int(r["lx"]))] = float(r["kernel_ms"])
        best = np.nanmin(ms)
        rel = np.ma.masked_invalid(best / ms)  # 1.0 = this kernel's fastest shape
        ax.imshow(rel, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        by, bx = np.unravel_index(np.nanargmin(ms), ms.shape)
        for (y, x), t in np.ndenumerate(ms):
            if np.isnan(t):
                ax.text(x, y, "-", ha="center", va="center", fontsize=7, color=MUTED)
            else:
                dark = rel[y, x] > 0.55  # white text on the dark end of the ramp
                ax.text(x, y, f"{t:.3g}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else TEXT,
                        fontweight="bold" if (y, x) == (by, bx) else "normal")
        ax.add_patch(plt.Rectangle((bx - 0.5, by - 0.5), 1, 1, fill=False, edgecolor=TEXT,
                                   linewidth=1.5))
        ax.set_title(f"{v}\nbest {LX_VALUES[bx]}x{LY_VALUES[by]}: {best:.3f} ms",
                     fontsize=8.5, loc="left", color=TEXT)
        ax.set_xticks(range(len(LX_VALUES)), [str(x) for x in LX_VALUES], fontsize=7)
        ax.set_yticks(range(len(LY_VALUES)), [str(y) for y in LY_VALUES], fontsize=7)
        ax.set_xlabel("work-group width LX", fontsize=7.5, color=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
    np.atleast_1d(axes)[0].set_ylabel("work-group height LY", fontsize=7.5, color=MUTED)
    r0 = rows[0]
    fig.suptitle(f"Kernel time (ms, median) by work-group shape, {r0['filter']}x{r0['filter']} "
                 f"filter, {r0['n']} x {r0['h']} x {r0['w']}, {r0['device']}\nDarker = faster "
                 f"relative to that kernel's best shape (boxed); '-' = shape not allowed",
                 fontsize=8.5, x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--filter", type=int, default=9, help="filter size (odd)")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="3 GPU runs")
    parser.add_argument("--plot", action="store_true", help="save results/sweep_wg.png")
    args = parser.parse_args()
    runs = 3 if args.quick else args.runs

    runner = KernelRunner()
    print(f"Device: {runner.device.name}  (GPU runs {runs}, filter {args.filter})")
    batch = add_rician(make_batch(16, 400), NOISE, seed=1)
    rows = sweep(runner, batch, args.filter, runs, time.strftime("%Y-%m-%d %H:%M"))
    print(f"wrote {append_csv('sweep_wg', rows)}")
    if args.plot:
        plot(rows, RESULTS / "sweep_wg.png")


if __name__ == "__main__":
    main()
