"""Synthetic shoulder-MRI-like test images, so kernel work never waits on real data.

Each image is a float32 slice in [0, 1] with a rough axial-shoulder layout: a dark
background with smooth intensity variation (like coil shading), a large round humeral
head, a smaller glenoid next to it, and a thin bright crescent on the glenoid rim
standing in for the labrum. Feature sizes scale with the image, so a 2048x2048 image
has the same anatomy as a 256x256 one, just sampled more finely. There is no noise:
src/noise.py adds Rician noise when an experiment needs it.

Images are deterministic for a given (size, seed), so CPU and GPU runs, and runs on
different days, see exactly the same pixels.

Usage (saves into data/):
    python src/synthetic.py                  # 16-slice 400x400 batch + one image per size
    python src/synthetic.py --sizes 256 4096
"""
import argparse
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SWEEP_SIZES = (256, 512, 1024, 2048)  # image-size sweep in the project plan


def _disk(xx, yy, cx, cy, rx, ry, soft):
    """Filled ellipse with a smooth edge `soft` pixels wide (1 inside, 0 outside)."""
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip((1.0 - r) * min(rx, ry) / soft + 0.5, 0.0, 1.0)


def shoulder_phantom(size: int, seed: int = 0) -> np.ndarray:
    """One size x size float32 slice in [0, 1] with humeral head, glenoid and labrum rim."""
    rng = np.random.default_rng(seed)
    s = float(size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    soft = max(s / 400.0, 0.5)  # edge width ~1 px at 400x400

    # small per-seed jitter so slices in a batch differ like neighbouring MRI slices
    j = rng.uniform(-0.02, 0.02, size=6) * s

    # dark background with low-frequency shading, and the soft-tissue outline of the shoulder
    shading = 0.08 + 0.05 * np.sin(xx / s * np.pi) * np.cos(yy / s * np.pi * 0.7)
    img = shading.astype(np.float32)
    img += 0.25 * _disk(xx, yy, 0.50 * s, 0.52 * s, 0.46 * s, 0.40 * s, soft * 4)

    # humeral head (bright, large) and glenoid (medium, smaller), with a joint space
    # of ~0.06*size between them (jitter is at most 0.04*size, so they never touch)
    hx, hy, hr = 0.38 * s + j[0], 0.50 * s + j[1], 0.18 * s + j[2] * 0.3
    gx, gy = 0.72 * s + j[3], 0.50 * s + j[4]
    grx, gry = 0.07 * s, 0.13 * s
    img += 0.35 * _disk(xx, yy, hx, hy, hr, hr, soft)
    img += 0.20 * _disk(xx, yy, gx, gy, grx, gry, soft)

    # labrum: a thin bright crescent on the glenoid rim facing the humeral head
    t = max(2.0 * s / 400.0, 1.0)  # rim thickness ~2 px at 400x400
    rim = _disk(xx, yy, gx, gy, grx + t, gry + t, soft) - _disk(xx, yy, gx, gy, grx, gry, soft)
    facing = np.clip((gx - 0.3 * grx - xx) / (0.4 * grx), 0.0, 1.0)  # left part of the rim only
    img += 0.35 * np.clip(rim, 0.0, 1.0) * facing

    # faint fine texture (trabecular bone / muscle fibres), fixed by the seed
    phase = rng.uniform(0, 2 * np.pi, size=2)
    texture = np.sin(xx / s * 60 + phase[0]) * np.sin(yy / s * 45 + phase[1])
    img += 0.02 * texture * _disk(xx, yy, hx, hy, hr, hr, soft)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def make_batch(n: int = 16, size: int = 400, seed: int = 0) -> np.ndarray:
    """(n, size, size) float32 batch; slice k uses seed + k."""
    return np.stack([shoulder_phantom(size, seed + k) for k in range(n)])


def size_series(sizes=SWEEP_SIZES, seed: int = 0) -> dict[int, np.ndarray]:
    """One image per size for the image-size sweep, all with the same anatomy."""
    return {sz: shoulder_phantom(sz, seed) for sz in sizes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=16, help="slices in the 400x400 batch")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SWEEP_SIZES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    batch = make_batch(args.n, 400, args.seed)
    np.save(args.out / "synthetic_batch.npy", batch)
    print(f"Saved synthetic_batch: {batch.shape} -> {args.out / 'synthetic_batch.npy'}")
    for sz, img in size_series(args.sizes, args.seed).items():
        p = args.out / f"synthetic_{sz}.npy"
        np.save(p, img)
        print(f"Saved synthetic_{sz}: {img.shape} -> {p}")


if __name__ == "__main__":
    main()
