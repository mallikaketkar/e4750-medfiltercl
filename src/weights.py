"""Filter weights shared by the CPU references and the GPU kernels.

Every Gaussian variant (naive, constant, tiled, separable) and its CPU reference must use
exactly these arrays, so any difference in output comes from the kernel, not the weights.

Filter sizes in the project sweep are 3, 5, 9 and 15 pixels per side, i.e. radius
R = 1, 2, 4, 7 (size = 2R + 1).
"""
import numpy as np

FILTER_SIZES = (3, 5, 9, 15)


def radius(size: int) -> int:
    """Radius R of an odd filter size 2R + 1."""
    if size < 1 or size % 2 == 0:
        raise ValueError(f"filter size must be odd and positive, got {size}")
    return size // 2


def default_sigma(R: int) -> float:
    """sigma = R / 2, so the window spans +-2 sigma (about 95% of the Gaussian's mass)."""
    return max(R / 2.0, 0.5)


def gaussian_1d(R: int, sigma: float | None = None) -> np.ndarray:
    """Normalized 1D Gaussian of length 2R + 1, float32, summing to 1."""
    sigma = default_sigma(R) if sigma is None else sigma
    x = np.arange(-R, R + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (g / g.sum()).astype(np.float32)


def gaussian_2d(R: int, sigma: float | None = None) -> np.ndarray:
    """(2R + 1) x (2R + 1) Gaussian, float32, summing to 1.

    Built as the outer product of gaussian_1d with itself, so the separable kernels
    (row pass, then column pass with gaussian_1d) compute the same filter.
    """
    g = gaussian_1d(R, sigma).astype(np.float64)
    return np.outer(g, g).astype(np.float32)
