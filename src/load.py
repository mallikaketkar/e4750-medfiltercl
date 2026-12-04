"""Load axial shoulder MRI slices as a normalized float32 batch for the OpenCL kernels.

Every loader returns a C-contiguous float32 array of shape (N, 400, 400): N slices, each
resized to 400 x 400 as in the SCOPE-MRI paper and scaled to [0, 1]. A slice is indexed
[row, col], so the kernels address pixel (x, y) of slice k as (k * H + y) * W + x, and a
whole batch can be filtered in one launch.

Supported inputs:
  * a SCOPE-MRI series folder of .dcm files (MIDRC layout: case_id/study_uid/series_uid/)
  * a .npy array of shape (H, W) or (N, H, W)
  * a 2D image (.png/.jpg), e.g. the Roboflow ShoulderMRI backup set

Usage (saves quick-test arrays into data/):
    python src/load.py data/scope-mri/<case_id>/<study_uid>/<series_uid>
"""
import argparse
from pathlib import Path

import numpy as np

SLICE_SIZE = 400  # SCOPE-MRI resizes every slice to 400 x 400
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_dicom_series(folder: str | Path) -> tuple[np.ndarray, str]:
    """Read one MRI series (one sequence) as raw intensities, shape (N, H, W).

    Slices are ordered along the scan axis by ImagePositionPatient (falling back to
    InstanceNumber), and RescaleSlope / RescaleIntercept are applied when present.
    Returns the volume and the series description (e.g. "AX PD FS").
    """
    import pydicom

    slices = []
    for f in sorted(Path(folder).iterdir()):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(f))
        except Exception:
            continue  # not a DICOM file
        if "PixelData" in ds:
            slices.append(ds)
    if not slices:
        raise FileNotFoundError(f"no DICOM images found in {folder}")

    series = {getattr(ds, "SeriesInstanceUID", None) for ds in slices}
    if len(series) > 1:
        raise ValueError(f"{folder} mixes {len(series)} series; point at one series_uid folder")

    def position(ds) -> float:
        if "ImagePositionPatient" in ds and "ImageOrientationPatient" in ds:
            # distance along the slice normal, valid for any scan orientation
            o = np.array(ds.ImageOrientationPatient, dtype=float)
            return float(np.dot(np.cross(o[:3], o[3:]), np.array(ds.ImagePositionPatient, dtype=float)))
        return float(getattr(ds, "InstanceNumber", 0))

    slices.sort(key=position)
    shape = slices[0].pixel_array.shape
    vol = np.empty((len(slices), *shape), dtype=np.float32)
    for k, ds in enumerate(slices):
        if ds.pixel_array.shape != shape:
            raise ValueError(f"slice {k} has shape {ds.pixel_array.shape}, expected {shape}")
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        vol[k] = ds.pixel_array.astype(np.float32) * slope + intercept
    return vol, str(getattr(slices[0], "SeriesDescription", ""))


def read_npy(path: str | Path) -> np.ndarray:
    """Read a (H, W) or (N, H, W) array saved with np.save."""
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"expected (H, W) or (N, H, W), got shape {arr.shape} from {path}")
    return arr


def read_image(path: str | Path) -> np.ndarray:
    """Read a 2D image as grayscale, shape (1, H, W)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"could not read image {path}")
    return img.astype(np.float32)[None]


def normalize(vol: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    """Scale to [0, 1] with the volume's 1st-99th intensity percentiles.

    MRI intensities have no fixed units (unlike CT), so a percentile window is used;
    it also stops a few very bright pixels from compressing the rest of the range.
    """
    lo, hi = np.percentile(vol, [p_lo, p_hi])
    if hi <= lo:  # blank image
        return np.zeros(vol.shape, dtype=np.float32)
    out = (np.clip(vol, lo, hi) - lo) / np.float32(hi - lo)
    return out.astype(np.float32)


def resize_slices(vol: np.ndarray, size: int = SLICE_SIZE) -> np.ndarray:
    """Resize every slice to size x size (area averaging when shrinking, bilinear when enlarging)."""
    import cv2

    n, h, w = vol.shape
    if (h, w) == (size, size):
        return np.ascontiguousarray(vol, dtype=np.float32)
    interp = cv2.INTER_AREA if size < min(h, w) else cv2.INTER_LINEAR
    out = np.empty((n, size, size), dtype=np.float32)
    for k in range(n):
        out[k] = cv2.resize(vol[k], (size, size), interpolation=interp)
    return out


def load_slices(path: str | Path, size: int = SLICE_SIZE) -> np.ndarray:
    """Load a DICOM series folder, .npy file or image as a (N, size, size) float32 batch in [0, 1]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if path.is_dir():
        raw, _ = read_dicom_series(path)
    elif path.suffix == ".npy":
        raw = read_npy(path)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        raw = read_image(path)
    else:
        raise ValueError(f"unsupported input {path}: use a DICOM series folder, .npy or image file")
    # normalize before resizing so the percentiles come from the original pixels
    return np.clip(resize_slices(normalize(raw), size), 0.0, 1.0)


def save_test_arrays(batch: np.ndarray, out_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Save the middle slice and the whole batch as .npy files for quick kernel tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "test_slice": np.ascontiguousarray(batch[batch.shape[0] // 2]),
        "test_batch": np.ascontiguousarray(batch),
    }
    paths = {}
    for name, arr in arrays.items():
        paths[name] = out_dir / f"{name}.npy"
        np.save(paths[name], arr)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path", help="DICOM series folder, .npy file or 2D image")
    parser.add_argument("--size", type=int, default=SLICE_SIZE, help="output slice size in pixels")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="where to save the .npy files")
    args = parser.parse_args()

    path = Path(args.path)
    if path.is_dir():
        desc = read_dicom_series(path)[1]
        print(f"Series description: {desc or '(none)'}")
    batch = load_slices(path, args.size)
    print(f"Loaded {path}: {batch.shape[0]} slices of {batch.shape[1]}x{batch.shape[2]}, "
          f"dtype = {batch.dtype}, range = [{batch.min():.3f}, {batch.max():.3f}]")
    for name, p in save_test_arrays(batch, args.out).items():
        print(f"Saved {name}: {np.load(p).shape} -> {p}")


if __name__ == "__main__":
    main()
