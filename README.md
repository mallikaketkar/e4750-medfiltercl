# MedFilterCL

GPU-accelerated medical image filtering in OpenCL (PyOpenCL), for EECS E4750.

A pipeline of Gaussian smoothing, bilateral denoising, histogram equalization and Sobel edge
detection on 2D slices and 3D CT/MRI volumes, with naive, constant-memory, tiled (local-memory)
and separable kernel variants benchmarked against CPU baselines.

**Team:** Mallika Ketkar, Durga Nair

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

Download into `data/` (ignored by git):

- [Medical Segmentation Decathlon](http://medicaldecathlon.com/) (e.g. Task09_Spleen)
- [DRIVE](https://drive.grand-challenge.org/) retinal images (registration required)
- [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (registration required)

## Reproduce everything

```bash
python run_all.py
```
