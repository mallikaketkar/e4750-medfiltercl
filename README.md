# Shoulder MRI on the GPU: OpenCL Denoising and Edge Detection

EECS E4750 (Fall 2026) final project, project ID **MKDN**.
**Team:** Mallika Ketkar (mk4481), Durga Nair (dn2679)

An OpenCL (PyOpenCL) pipeline that cleans axial shoulder MRI slices and finds the edge of the
glenoid labrum: denoise (separable Gaussian or edge-preserving bilateral), then Sobel edge
detection. We compare naive, constant-memory, tiled (local-memory) and separable kernels against
CPU baselines, sweep work-group sizes, and test whether `native_exp` speeds up the bilateral
filter enough to justify its precision loss (scored with PSNR and SSIM).

**In scope:** SCOPE-MRI standard (non-contrast) axial MRI, 2D slices resized to 400×400, three
filters (Gaussian, bilateral, Sobel). **Stretch:** 3D volumes.

## Layout

| Folder | Contents |
| --- | --- |
| `kernels/` | OpenCL `.cl` kernels |
| `src/` | Host code: data loading, kernel runner, CPU baselines, checks |
| `bench/` | Benchmark harness and plotting scripts |
| `results/` | CSVs and figures |
| `data/` | Datasets (not committed; see below) |

## Setup

```bash
pip install -r requirements.txt
clinfo -l                      # an OpenCL GPU device should be listed
python src/device_info.py
python src/hello_gpu.py
```

## Data

- **[SCOPE-MRI](https://github.com/sahilsethi0105/scope-mri)** ([paper](https://arxiv.org/abs/2504.20405)),
  hosted on [MIDRC](https://data.midrc.org/discovery/B0F4-W8N8) (free for academic use after
  registering). Files are DICOM, organized `case_id/study_uid/series_uid/*.dcm`; the plane and
  sequence of each series are in `series_description` in `mr_series_RSNA_20251007.tsv`.
- **Backup:** [Roboflow ShoulderMRI](https://universe.roboflow.com/shouldermri-g3eem/shouldermri-svqvs)
  (CC BY 4.0, 2D images), only if MIDRC access stalls.

Unzip into `data/` (ignored by git), then make the quick-test arrays from one axial series
(`data/test_slice.npy`, 400×400, and `data/test_batch.npy`, every slice of the series):

```bash
python src/load.py data/scope-mri/<case_id>/<study_uid>/<series_uid>
```

`src/load.py` also reads `.npy` arrays and 2D images, and always returns float32 slices of shape
`(N, 400, 400)` scaled to 0–1 with the 1st–99th intensity percentiles.

## Reproduce everything

```bash
python run_all.py
```
