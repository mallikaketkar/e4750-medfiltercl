"""Rician noise: the noise model of magnitude MRI, used for the PSNR / SSIM tests.

An MRI scanner measures a complex signal; both the real and imaginary channels get
independent Gaussian noise, and the image is the magnitude:

    noisy = sqrt((clean + n1)^2 + n2^2),   n1, n2 ~ N(0, sigma^2)

So the noise is Rician where there is signal and Rayleigh in the dark background (which
is why the background never averages to zero). For clean images in [0, 1], sigma is a
fraction of full scale, e.g. 0.05 = 5% noise (BrainWeb uses the same convention).

The result is not clipped, so a few pixels can exceed 1; metrics use data_range = 1.
"""
from __future__ import annotations

import numpy as np


def add_rician(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Add Rician noise to a clean image.

    Args:
        img: clean slice (H, W) or batch (N, H, W), values in [0, 1].
        sigma: noise level as a fraction of full scale (0.05 = 5%).
        seed: random seed; the same seed always gives the same noise, so CPU and GPU
            runs (and runs on different days) see identical input.

    Returns:
        Noisy float32 copy of img (img itself is not changed).
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    img = np.asarray(img, dtype=np.float32)
    if sigma == 0:  # no noise requested: return an unchanged copy
        return img.copy()
    rng = np.random.default_rng(seed)
    # independent Gaussian noise for the real (n1) and imaginary (n2) channels
    n1 = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    n2 = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    # the image is the magnitude of the noisy complex signal (clean signal is real-valued)
    return np.sqrt((img + n1) ** 2 + n2 ** 2).astype(np.float32)


if __name__ == "__main__":
    # Smoke test 1: on a black image the noise is pure Rayleigh, whose mean is known.
    flat = np.zeros((400, 400), dtype=np.float32)
    bg = add_rician(flat, 0.05)
    # Rayleigh mean is sigma * sqrt(pi / 2) ~= 0.0627 for sigma = 0.05
    print(f"background mean {bg.mean():.4f} (Rayleigh theory {0.05 * np.sqrt(np.pi / 2):.4f})")
    # Smoke test 2: the same seed must give exactly the same noise.
    assert np.array_equal(add_rician(flat, 0.05, seed=1), add_rician(flat, 0.05, seed=1))
    print("noise: OK")
