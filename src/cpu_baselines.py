"""CPU baselines: the references every GPU kernel is checked against and timed against.

All functions take one slice (H, W) or a batch (N, H, W) of float32 in [0, 1] and filter
each slice on its own (a 3D SciPy call would also filter across slices, which the GPU
kernels do not do). Borders clamp to the nearest edge pixel everywhere, matching the
kernels' clamp().

Two roles, kept separate on purpose:

* Correctness references (exact, same maths as the kernels):
    gaussian      SciPy convolve with weights.gaussian_2d
    sobel         SciPy Sobel x / y, then the gradient magnitude sqrt(gx^2 + gy^2)
    bilateral     NumPy, same square window, clamp borders and single exp per
                  neighbour as kernels/bilateral.cl

* Speed baseline for the bilateral filter:
    bilateral_opencv  cv2.bilateralFilter. It is fast, but NOT a correctness reference:
                      it uses a round (not square) window and a lookup table for the range
                      weights, so it differs from our kernel by more than 1e-4.

OpenCV runs on several threads by default and SciPy on one. Call single_thread() before
timing so every CPU number is single-threaded (and say so in the report).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from weights import default_sigma, gaussian_2d

# Sobel weights, row-major [dy][dx]: gx = d/dx (left to right), gy = d/dy (top to bottom)
# Each is a [-1, 0, 1] derivative in one direction combined with [1, 2, 1] smoothing in the
# other, so the edge estimate is less sensitive to single-pixel noise
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float32)

# Range sigma for the bilateral filter. Images are scaled to [0, 1], so 0.1 means
# neighbours more than about 0.1 brighter or darker get little weight
DEFAULT_SIGMA_R = 0.1


def _per_slice(fn, image: np.ndarray) -> np.ndarray:
    """Apply a 2D function to a slice, or to every slice of a batch.

    Args:
        fn: function taking one (H, W) slice and returning an (H, W) result.
        image: one slice (H, W) or a batch (N, H, W).

    Returns:
        float32 array with the same shape as image.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:  
    # a single slice filtered directly
        return fn(image).astype(np.float32)
    if image.ndim != 3:
        raise ValueError(f"expected (H, W) or (N, H, W), got shape {image.shape}")
    # a batch: filter each slice separately and stack the results back into (N, H, W)
    return np.stack([fn(s) for s in image]).astype(np.float32)


def single_thread() -> None:
    """Make OpenCV single-threaded so CPU baselines are comparable to SciPy."""
    import cv2  
    # imported here so the rest of the module works without OpenCV

    cv2.setNumThreads(1)


# ---- Gaussian ---------------------------------------------------------------------------

def gaussian(image: np.ndarray, R: int, sigma: float | None = None) -> np.ndarray:
    """2D Gaussian blur of radius R, using the same weights as every GPU variant.

    Args:
        image: slice (H, W) or batch (N, H, W).
        R: filter radius; the window is (2R + 1) x (2R + 1).
        sigma: Gaussian sigma in pixels; defaults to R / 2 (see weights.default_sigma).

    Returns:
        The blurred image, float32, same shape as image.
    """
    w = gaussian_2d(R, sigma)  
    # shared weights, so CPU and GPU compute the same filter
    # mode="nearest" repeats the edge pixel outside the image, like clamp() in the kernels
    return _per_slice(lambda s: ndimage.convolve(s, w, mode="nearest"), image)


# ---- Sobel ------------------------------------------------------------------------------

def sobel_xy(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical Sobel gradients.

    Args:
        image: slice (H, W) or batch (N, H, W).

    Returns:
        (gx, gy): change in brightness from left to right and from top to bottom.
    """
    # axis=1 is the column (x) direction, axis=0 the row (y) direction of each slice
    gx = _per_slice(lambda s: ndimage.sobel(s, axis=1, mode="nearest"), image)
    gy = _per_slice(lambda s: ndimage.sobel(s, axis=0, mode="nearest"), image)
    return gx, gy


def sobel(image: np.ndarray) -> np.ndarray:
    """Sobel edge strength (gradient magnitude), which is what the Sobel kernels write.

    Args:
        image: slice (H, W) or batch (N, H, W).

    Returns:
        sqrt(gx^2 + gy^2) per pixel: large on edges, near zero in flat regions.
    """
    gx, gy = sobel_xy(image)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


# ---- Bilateral --------------------------------------------------------------------------

def bilateral(image: np.ndarray, R: int, sigma_s: float | None = None,
              sigma_r: float = DEFAULT_SIGMA_R) -> np.ndarray:
    """Exact bilateral filter, the correctness reference for kernels/bilateral.cl.

    For each pixel p and each neighbour q in the (2R+1) x (2R+1) window:
        w = exp(-(dx^2 + dy^2) / (2 sigma_s^2) - (I_q - I_p)^2 / (2 sigma_r^2))
        out_p = sum(w * I_q) / sum(w)
    Computed in float64, so it is a fair reference for the float32 kernel.

    Args:
        image: slice (H, W) or batch (N, H, W).
        R: filter radius.
        sigma_s: spatial sigma in pixels; defaults to R / 2.
        sigma_r: range sigma in intensity units (images are 0-1).

    Returns:
        The filtered image, float32, same shape as image.
    """
    sigma_s = default_sigma(R) if sigma_s is None else sigma_s
    # precompute 1 / (2 sigma^2) so the loop only multiplies
    inv_s = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_r = 1.0 / (2.0 * sigma_r * sigma_r)

    def one(s: np.ndarray) -> np.ndarray:
        s = s.astype(np.float64)
        h, w = s.shape
        # pad by R pixels with copies of the edge so every window fits (= clamp borders)
        padded = np.pad(s, R, mode="edge")
        num = np.zeros_like(s)  
        # running sum of w * I_q for every pixel
        den = np.zeros_like(s)  
        # running sum of w for every pixel
        
        # Instead of looping over pixels, loop over the (2R+1)^2 window offsets and
        # process the whole image at once for each offset (much faster in NumPy)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                q = padded[R + dy:R + dy + h, R + dx:R + dx + w]  
                # neighbour at (dx, dy)
                wt = np.exp(-(dx * dx + dy * dy) * inv_s - (q - s) ** 2 * inv_r)
                num += wt * q
                den += wt
        return num / den  
        # normalized weighted average

    return _per_slice(one, image)


def bilateral_opencv(image: np.ndarray, R: int, sigma_s: float | None = None,
                     sigma_r: float = DEFAULT_SIGMA_R) -> np.ndarray:
    """OpenCV bilateral filter: the CPU speed baseline (not a correctness reference).

    Args:
        image: slice (H, W) or batch (N, H, W).
        R: filter radius (OpenCV takes the diameter, 2R + 1).
        sigma_s: spatial sigma in pixels; defaults to R / 2.
        sigma_r: range sigma in intensity units.

    Returns:
        The filtered image, float32, same shape as image.
    """
    import cv2

    sigma_s = default_sigma(R) if sigma_s is None else sigma_s
    # OpenCV's argument order is (src, diameter, sigmaColor, sigmaSpace)
    # BORDER_REPLICATE repeats the edge pixel, like clamp() in our kernels
    return _per_slice(lambda s: cv2.bilateralFilter(s, 2 * R + 1, sigma_r, sigma_s,
                                                    borderType=cv2.BORDER_REPLICATE), image)


if __name__ == "__main__":
    # test: run each baseline on two synthetic slices and print the output range
    from synthetic import make_batch

    batch = make_batch(2, 400)
    for name, out in [("gaussian R=2", gaussian(batch, 2)), ("sobel", sobel(batch)),
                      ("bilateral R=2", bilateral(batch, 2)),
                      ("bilateral_opencv R=2", bilateral_opencv(batch, 2))]:
        print(f"{name:22s} shape {out.shape}, range [{out.min():.3f}, {out.max():.3f}]")
    # OpenCV should differ from the exact filter by more than 1e-4 (round window, lookup
    # table) which is why it is only used for timing
    diff = np.abs(bilateral(batch, 2) - bilateral_opencv(batch, 2)).max()
    print(f"exact vs OpenCV bilateral max difference: {diff:.2e} (expected > 1e-4)")
