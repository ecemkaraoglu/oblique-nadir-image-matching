# Oblique-to-Nadir Image Matching

Evaluation framework for matching an **oblique aerial image** to a **nadir (top-down) reference image**
of the same area, the core step of vision-based, GPS-free UAV localization. It measures how well
modern image matchers recover the oblique camera's **orientation** (relative pose, degrees) and its
**metric position** (absolute pose via PnP, meters), together with their speed and GPU memory.

All matchers are run through [vismatch](https://github.com/gmberton/vismatch) under identical
conditions: same pairs, same 512 × 512 input, same pose estimation, same hardware.

---

## Contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Data and model weights](#data-and-model-weights)
- [1. Pair selection](#1-pair-selection)
- [2. Relative pose evaluation](#2-relative-pose-evaluation)
- [3. Metric localization with PnP](#3-metric-localization-with-pnp)
- [4. RoMa v2 configurations](#4-roma-v2-configurations)
- [Metrics](#metrics)
- [Results](#results)
- [Evaluated matchers](#evaluated-matchers)
- [Reference results](#reference-results)
- [vismatch modifications](#vismatch-modifications)
- [References](#references)
- [Acknowledgements](#acknowledgements)

---

## Overview

```
 oblique image ─┐
                ├─► matcher ─► correspondences ─┬─► Essential matrix + RANSAC ─► relative pose error  (deg)
 nadir image ───┘                               │
                                                └─► nadir depth → 3D points ─► PnP ─► camera center,
                                                                                   rotation and ground
                                                                                   projection errors (m)
```

| Step | What it does | Datasets |
|---|---|---|
| Pair selection | Classifies every image as nadir or oblique by its tilt and builds oblique–nadir pairs with ground truth. A **normal** set covers the range of view angles; a **hard** set keeps pairs with little shared area and a large view-angle difference. | AerialMegaDepth (6 scenes), BlendedMVS (6 scenes) |
| Relative pose | Estimates the Essential matrix from each matcher's correspondences (poselib, RANSAC) and compares the recovered rotation and translation direction with ground truth. | both |
| Metric localization | Lifts the matched nadir pixels to 3D with the nadir depth map and solves the absolute pose of the oblique camera with PnP. Reports errors in meters. | AerialMegaDepth (4 scenes) |

---

## Repository structure

```
.
├── Dockerfile                       software environment (see Quick start)
├── README.md
│
├── aerialmegadepth/
│   ├── find_true_up.py              scene up vector (trimmed plane fit on the sparse point cloud)
│   ├── select_pairs_v2.py           normal set selection
│   ├── select_pairs_hard_v2.py      hard set selection
│   ├── run_matchers_auc.py          relative pose evaluation
│   ├── pnp/
│   │   ├── check_depth_consistency.py   check: depth maps vs. sparse 3D points
│   │   ├── test_pnp_gt_matches.py       check: PnP with ground-truth correspondences
│   │   ├── run_matchers_pnp.py          relative pose + PnP absolute pose for every matcher
│   │   └── compute_ground_error.py      ground projection error and its AUC
│   └── pairs/                       pair sets used for all results (CSV + .meta.txt)
│
├── blendedmvs/
│   ├── blendedmvs_io.py             dataset reader (cameras, depth maps, pair geometry)
│   ├── scene_labels.py              scene id <-> short label (S01 ... S29)
│   ├── find_true_up_bmvs.py         scene up vector and reliability verdict
│   ├── select_pairs_bmvs.py         hard set selection
│   ├── run_matchers_auc_bmvs.py     relative pose evaluation
│   ├── run_romav2_res_bmvs.py       relative pose evaluation with a chosen RoMa v2 resolution
│   ├── up_bmvs_large.csv            up vectors used for pair selection
│   ├── scene_ids.csv                S01 ... S29 -> BlendedMVS scene id
│   └── pairs/                       pair sets used for all results (CSV + .meta.txt)
│
├── vismatch_overlay/vismatch/       modified vismatch files (see vismatch modifications)
│
└── reference_results/               per-scene result CSVs behind the reported tables
    ├── aerialmegadepth/
    │   ├── relative_pose/
    │   └── pnp/
    │       ├── runs/                step 1: PnP results per matcher
    │       └── ground_error/        step 2: ground projection error computed from step 1
    └── blendedmvs/hard/
```

Every pair CSV has a `.meta.txt` file next to it that records all parameters of the run that produced it.

---

## Quick start

**Requirements:** a Linux host with an NVIDIA GPU, a recent driver, Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/ecemkaraoglu/oblique-nadir-image-matching.git
cd oblique-nadir-image-matching

docker build -t oblique-nadir-image-matching .

docker run --gpus all -it --rm \
    -v /path/to/data:/data \
    -v /path/to/rdd_weights:/opt/rdd_latest/weights \
    -v $(pwd)/outputs:/workspace/outputs \
    oblique-nadir-image-matching
```

The image contains Ubuntu 24.04, Python 3.12, PyTorch 2.11.0 (CUDA 12.8), vismatch at commit
`18fc570` with the changes in `vismatch_overlay/`, LoMa and the latest official RDD release.
All commands below are run inside the container from `/workspace`.

---

## Data and model weights

The datasets are not included. Download them from the official sources and mount them under `/data`:

| Dataset | Source | Expected layout |
|---|---|---|
| AerialMegaDepth | [kvuong2711/aerial-megadepth](https://github.com/kvuong2711/aerial-megadepth) | `/data/aerialmegadepth/<scene>/sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric/` with `images/`, `sparse-txt/`, `depths/` |
| BlendedMVS (low-res) | [YoYo000/BlendedMVS](https://github.com/YoYo000/BlendedMVS) | `/data/BlendedMVS/<scene_id>/` with `blended_images/`, `cams/`, `rendered_depth_maps/` |

Scenes used:

- **AerialMegaDepth:** `0001`, `0003`, `0005`, `0015`, `0016`, `0024`; PnP evaluation on `0001`, `0003`, `0005`, `0015`
- **BlendedMVS:** S05, S07, S11, S17, S22, S26 (ids in `blendedmvs/scene_ids.csv`)

**Weights.** vismatch downloads each matcher's weights on first use. The latest RDD weights
(`rdd.pth`, `rdd_lg.pth`) must be downloaded from the `weights` folder linked in the
[official RDD repository](https://github.com/xtcpete/rdd) and mounted at `/opt/rdd_latest/weights`.

For the commands below:

```bash
S=sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric
D=/data/aerialmegadepth/0001/$S
```

---

## 1. Pair selection

The pair sets used for every reported number are already in `aerialmegadepth/pairs/` and
`blendedmvs/pairs/`. The commands below regenerate them.

| Set | Criteria |
|---|---|
| AerialMegaDepth normal (`p20`) | nadir tilt ≤ 10°, oblique tilt ≥ 12°, co-visibility ≥ 0.10, ≥ 50 shared 3D points, stratified over view angle |
| AerialMegaDepth hard | co-visibility ≤ 0.10, ≥ 15 shared 3D points, view angle ≥ 30°, up to 60 pairs per scene |
| BlendedMVS hard | co-visibility ≤ 0.10, ≥ 15 shared points, oblique tilt ≤ 80°, up to 60 pairs per scene |

### Scene up vectors

The tilt of each image is measured against the scene's up direction, estimated from the
reconstruction:

```bash
python aerialmegadepth/find_true_up.py \
    --scene_paths /data/aerialmegadepth/{0001,0003,0005,0015,0016,0024}/$S \
    --labels 0001 0003 0005 0015 0016 0024 \
    --out_csv outputs/up_aerialmegadepth.csv

python blendedmvs/find_true_up_bmvs.py --root /data/BlendedMVS --out_csv outputs/up_bmvs.csv
```

AerialMegaDepth up vectors used for the pair sets:

| Scene | 0001 | 0003 | 0005 | 0015 | 0016 | 0024 |
|---|---|---|---|---|---|---|
| Up vector | -0.014 -0.005 1.0 | 0.013 0.004 1.0 | -0.023 -0.009 1.0 | 0.043 -0.005 0.999 | 0.005 -0.010 1.0 | 0.003 -0.001 1.0 |

The BlendedMVS values are in `blendedmvs/up_bmvs_large.csv`.

### AerialMegaDepth normal set

```bash
python aerialmegadepth/select_pairs_v2.py \
    --scene_path $D --scene 0001 --up -0.014 -0.005 1.0 \
    --skip_up_looking --min_covis 0.1 --min_shared_pts 50 --per_bin 20 --max_pairs 95 \
    --tag p20 --output_dir outputs/pairs
```

### AerialMegaDepth hard set

```bash
python aerialmegadepth/select_pairs_hard_v2.py \
    --scene_path $D --scene 0001 --up -0.014 -0.005 1.0 \
    --skip_up_looking --covis_max 0.10 --min_shared_pts 15 --view_angle_min 30 --max_pairs 60 \
    --tag hard --output_dir outputs/pairs --save
```

Without `--save` the script only prints the selection. Repeat for each scene with its up vector.

### BlendedMVS hard set

```bash
python blendedmvs/select_pairs_bmvs.py \
    --scene_dir /data/BlendedMVS/5af02e904c8216544b4ab5a2 \
    --up_csv blendedmvs/up_bmvs_large.csv --output_dir outputs/pairs_bmvs --tag hard \
    --min_covis 0.0 --max_covis 0.10 --min_shared_pts 15 --oblique_max 80 \
    --no_bins --max_pairs 60 --seed 42
```

---

## 2. Relative pose evaluation

### AerialMegaDepth

```bash
python aerialmegadepth/run_matchers_auc.py \
    --pairs_csv aerialmegadepth/pairs/selected_pairs_0001_p20.csv \
    --images_dir $D/images --sparse_dir $D/sparse-txt \
    --output_dir outputs/results --output_csv results_0001_p20.csv --scene 0001 \
    --max_pairs 1000 \
    --matchers romav2 matchanything-roma loma loma-r master steerers gim-lightglue ufm roma se2loftr matchanything-eloftr eloftr xoftr rdd-latest rdd-latest-star rdd-latest-lightglue
```

For the hard set use `selected_pairs_<scene>_hard.csv`.

### BlendedMVS

```bash
python blendedmvs/run_matchers_auc_bmvs.py \
    --pairs_csv blendedmvs/pairs/selected_pairs_5af02e904c8216544b4ab5a2_hard.csv \
    --scene_dir /data/BlendedMVS/5af02e904c8216544b4ab5a2 --scene S05 \
    --output_dir outputs/results_bmvs --output_csv results_S05_hard.csv --max_pairs 60 \
    --matchers romav2 matchanything-roma loma loma-r master steerers gim-lightglue ufm roma se2loftr matchanything-eloftr eloftr xoftr rdd-latest rdd-latest-star rdd-latest-lightglue
```

### Matchers that need their own process

Run these with the same command, `--matchers <name>` and a separate `--output_csv`:

- **gim-dkm:** on a 12 GB GPU it runs out of memory when loaded together with other matchers.
- **minima-roma** (hard set only): MatchAnything ships a top-level `src` package that shadows
  MINIMA's `src.utils.load_model` once it has been imported.

---

## 3. Metric localization with PnP

AerialMegaDepth only. The nadir image and its depth map act as a 3D map; the oblique camera's
absolute pose is solved from the matched points.

### Ground-truth checks

```bash
python aerialmegadepth/pnp/check_depth_consistency.py --scene_dir $D \
    --pairs_csv aerialmegadepth/pairs/selected_pairs_0001_p20.csv \
    --output_csv outputs/depth_check_0001.csv

python aerialmegadepth/pnp/test_pnp_gt_matches.py --scene_dir $D \
    --pairs_csv aerialmegadepth/pairs/selected_pairs_0001_p20.csv --up=-0.014,-0.005,1.0 \
    --output_csv outputs/pnp_gt_test_0001.csv
```

### Step 1: PnP for each matcher

```bash
python aerialmegadepth/pnp/run_matchers_pnp.py \
    --pairs_csv aerialmegadepth/pairs/selected_pairs_0001_p20.csv --scene_dir $D --scene 0001 \
    --up=-0.014,-0.005,1.0 --output_dir outputs/pnp/normal/scene_0001 \
    --output_csv results_pnp_0001_p20_romav2.csv --matchers romav2
```

One CSV per matcher, named `results_pnp_<scene>_<set>_<matcher>.csv` (`<set>` is `p20` or `hard`),
with the relative pose errors and the PnP errors: camera center (total and East / North / Up) and
absolute rotation. PnP is solved with OpenCV: RANSAC with P3P (2 px threshold, 10 000 iterations),
EPnP on the inliers, then Levenberg–Marquardt refinement.

### Step 2: ground projection error

```bash
python aerialmegadepth/pnp/compute_ground_error.py \
    --results_dir outputs/pnp/normal/scene_0001 --scene_dir $D --scene 0001 --set p20 \
    --up=-0.014,-0.005,1.0 --output_dir outputs/ground_error/normal/scene_0001
```

Reads the step-1 CSVs and evaluates a 16 × 16 pixel grid of the oblique image on the ground plane
given by the scene up vector and the median height of the sparse 3D points. Writes
`ground_error_<scene>_<set>_pairs.csv` (per pair) and `ground_error_<scene>_<set>_auc.csv` (AUC per matcher).

---

## 4. RoMa v2 configurations

All matchers receive 512 × 512 inputs and run in float32. RoMa v2 was additionally evaluated at
three internal resolutions:

| Configuration | H_lr = W_lr | H_hr = W_hr |
|---|---|---|
| 512, no HR (default here) | 512 | None |
| 640, no HR | 640 | None |
| 800 + 1024 HR | 800 | 1024 |

- **AerialMegaDepth:** change the four `H_lr`, `W_lr`, `H_hr`, `W_hr` assignments in
  `/opt/vismatch/vismatch/im_models/romav2.py` and rerun with `--matchers romav2`.
- **BlendedMVS:** `run_romav2_res_bmvs.py` sets them from the command line and passes every other
  argument to `run_matchers_auc_bmvs.py` (`--hr 0` disables the high-resolution refinement):

```bash
python blendedmvs/run_romav2_res_bmvs.py --lr 640 --hr 0 \
    --pairs_csv blendedmvs/pairs/selected_pairs_5af02e904c8216544b4ab5a2_hard.csv \
    --scene_dir /data/BlendedMVS/5af02e904c8216544b4ab5a2 --scene S05 \
    --output_dir outputs/results_bmvs --output_csv results_S05_hard_romav2_640.csv \
    --max_pairs 60 --matchers romav2
```

---

## Metrics

| Metric | Definition | AUC thresholds |
|---|---|---|
| Relative pose error | max(rotation error, translation direction error), both as angles | 1, 2, 3, 5, 10, 15° |
| Camera center error | distance between estimated and ground-truth camera centers; also per East / North / Up axis | 0.5, 1, 2, 3, 5, 10, 15, 30 m |
| Absolute rotation error | geodesic angle between estimated and ground-truth camera rotations | 1, 2, 3, 5, 10, 15° |
| Ground projection error | median ground-plane error over a 16 × 16 grid of the oblique image | 0.5, 1, 2, 3, 5, 10, 15, 30 m |
| Speed | pairs per second | |
| Memory | peak GPU memory of the matcher (GB) | |

**AUC@θ** is the area under the recall curve up to θ, divided by θ (the SuperGlue protocol). A pair
whose pose cannot be estimated counts with infinite error. AUC is computed in each scene and then
averaged over the scenes.

## Results

All values are AUC (see [Metrics](#metrics)), computed per scene and averaged over scenes; higher is better. In every AUC and pair/s column the best three values are in bold. GB is peak GPU memory. The three RoMa v2 rows are the three internal resolutions described in [RoMa v2 configurations](#4-roma-v2-configurations). The per-axis (East / North / Up) camera center errors are in the per-pair CSVs under `reference_results/`.

### Relative pose

#### AerialMegaDepth, normal set

525 pairs, 6 scenes.

| Matcher | AUC@1° | AUC@2° | AUC@3° | AUC@5° | AUC@10° | AUC@15° | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.919** | **0.958** | **0.973** | **0.984** | **0.992** | **0.995** | 1.29 | 7.207 |
| romav2 (640, no HR) | **0.904** | **0.951** | **0.968** | **0.981** | **0.990** | **0.994** | 3.49 | 3.783 |
| romav2 (512, no HR) | **0.899** | **0.949** | **0.966** | **0.980** | **0.990** | **0.993** | 5.24 | 2.991 |
| gim-dkm | 0.857 | 0.928 | 0.952 | 0.971 | **0.986** | 0.990 | 0.15 | 13.921 |
| matchanything-roma | 0.776 | 0.883 | 0.921 | 0.950 | 0.972 | 0.980 | 1.34 | 5.421 |
| loma-r | 0.623 | 0.792 | 0.858 | 0.911 | 0.954 | 0.968 | 5.82 | 1.425 |
| loma | 0.629 | 0.797 | 0.861 | 0.911 | 0.949 | 0.963 | 5.63 | 1.418 |
| master | 0.493 | 0.701 | 0.788 | 0.864 | 0.925 | 0.946 | 1.68 | 4.321 |
| steerers | 0.549 | 0.713 | 0.782 | 0.844 | 0.898 | 0.918 | 8.34 | 1.712 |
| gim-lightglue | 0.368 | 0.592 | 0.704 | 0.809 | 0.895 | 0.924 | **17.83** | 1.472 |
| ufm | 0.367 | 0.589 | 0.697 | 0.804 | 0.896 | 0.930 | 5.12 | 3.927 |
| roma | 0.655 | 0.736 | 0.769 | 0.799 | 0.830 | 0.842 | 1.00 | 5.397 |
| se2loftr | 0.261 | 0.406 | 0.504 | 0.626 | 0.755 | 0.810 | 14.12 | 2.047 |
| matchanything-eloftr | 0.286 | 0.401 | 0.457 | 0.519 | 0.597 | 0.634 | 16.85 | 2.042 |
| eloftr | 0.185 | 0.235 | 0.256 | 0.278 | 0.301 | 0.312 | **21.98** | 0.863 |
| xoftr | 0.147 | 0.179 | 0.194 | 0.211 | 0.228 | 0.234 | **16.97** | 1.908 |
| rdd-lightglue | 0.088 | 0.131 | 0.156 | 0.183 | 0.214 | 0.229 | 3.95 | 3.036 |
| rdd | 0.081 | 0.115 | 0.136 | 0.159 | 0.187 | 0.201 | 4.25 | 2.992 |
| rdd-star | 0.073 | 0.105 | 0.129 | 0.155 | 0.185 | 0.200 | 1.85 | 3.279 |

#### AerialMegaDepth, hard set

342 pairs, 6 scenes (view angle ≥ 30°, co-visibility ≤ 0.10).

| Matcher | AUC@1° | AUC@2° | AUC@3° | AUC@5° | AUC@10° | AUC@15° | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.755** | **0.852** | **0.889** | **0.928** | **0.955** | **0.964** | 1.29 | 7.207 |
| romav2 (640, no HR) | **0.710** | **0.823** | **0.869** | **0.909** | **0.944** | **0.957** | 3.51 | 3.783 |
| romav2 (512, no HR) | **0.686** | **0.799** | **0.846** | **0.894** | **0.937** | **0.955** | 5.07 | 2.991 |
| gim-dkm | 0.621 | 0.742 | 0.791 | 0.838 | 0.877 | 0.894 | 0.17 | 12.789 |
| loma | 0.326 | 0.515 | 0.603 | 0.691 | 0.783 | 0.823 | 5.55 | 1.418 |
| loma-r | 0.348 | 0.513 | 0.593 | 0.679 | 0.769 | 0.812 | 5.78 | 1.425 |
| matchanything-roma | 0.404 | 0.526 | 0.583 | 0.644 | 0.705 | 0.731 | 1.35 | 5.421 |
| master | 0.208 | 0.362 | 0.453 | 0.547 | 0.649 | 0.693 | 1.69 | 4.321 |
| roma | 0.333 | 0.419 | 0.462 | 0.505 | 0.551 | 0.573 | 1.01 | 5.400 |
| ufm | 0.097 | 0.239 | 0.335 | 0.457 | 0.601 | 0.672 | 5.14 | 3.930 |
| minima-roma | 0.279 | 0.341 | 0.377 | 0.415 | 0.454 | 0.471 | 0.63 | 7.002 |
| gim-lightglue | 0.083 | 0.201 | 0.279 | 0.367 | 0.476 | 0.528 | **18.25** | 1.472 |
| steerers | 0.136 | 0.221 | 0.271 | 0.335 | 0.416 | 0.451 | 7.95 | 1.712 |
| se2loftr | 0.048 | 0.108 | 0.160 | 0.226 | 0.313 | 0.360 | 15.19 | 2.050 |
| matchanything-eloftr | 0.037 | 0.061 | 0.079 | 0.101 | 0.125 | 0.136 | **17.85** | 2.041 |
| eloftr | 0.035 | 0.051 | 0.056 | 0.064 | 0.073 | 0.079 | **21.41** | 0.863 |
| xoftr | 0.019 | 0.028 | 0.033 | 0.040 | 0.048 | 0.050 | 17.28 | 1.172 |
| rdd-lightglue | 0.010 | 0.016 | 0.019 | 0.025 | 0.032 | 0.036 | 3.85 | 3.036 |
| rdd | 0.007 | 0.012 | 0.016 | 0.019 | 0.025 | 0.027 | 4.12 | 2.992 |
| rdd-star | 0.002 | 0.006 | 0.008 | 0.011 | 0.019 | 0.021 | 1.76 | 3.279 |

#### BlendedMVS, hard set

360 pairs, 6 scenes (co-visibility ≤ 0.10).

| Matcher | AUC@1° | AUC@2° | AUC@3° | AUC@5° | AUC@10° | AUC@15° | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.493** | **0.646** | **0.720** | **0.787** | **0.851** | **0.874** | 1.30 | 7.207 |
| romav2 (640, no HR) | **0.382** | **0.545** | **0.630** | **0.722** | **0.806** | **0.841** | 3.56 | 3.783 |
| romav2 (512, no HR) | **0.368** | **0.531** | **0.611** | **0.698** | **0.779** | **0.813** | 5.32 | 2.991 |
| gim-dkm | 0.267 | 0.421 | 0.500 | 0.586 | 0.676 | 0.711 | 0.16 | 12.789 |
| loma | 0.096 | 0.182 | 0.241 | 0.325 | 0.450 | 0.513 | 5.61 | 1.418 |
| loma-r | 0.083 | 0.165 | 0.227 | 0.307 | 0.423 | 0.484 | 5.81 | 1.425 |
| master | 0.064 | 0.144 | 0.206 | 0.306 | 0.452 | 0.535 | 1.68 | 4.321 |
| matchanything-roma | 0.107 | 0.183 | 0.226 | 0.275 | 0.328 | 0.351 | 1.37 | 5.421 |
| roma | 0.117 | 0.160 | 0.179 | 0.196 | 0.215 | 0.223 | 1.00 | 5.397 |
| ufm | 0.024 | 0.060 | 0.095 | 0.165 | 0.293 | 0.373 | 5.20 | 3.927 |
| gim-lightglue | 0.008 | 0.021 | 0.037 | 0.071 | 0.134 | 0.177 | **19.30** | 1.472 |
| eloftr | 0.012 | 0.023 | 0.032 | 0.043 | 0.057 | 0.066 | **21.88** | 0.863 |
| rdd-lightglue | 0.004 | 0.015 | 0.026 | 0.040 | 0.060 | 0.074 | 3.81 | 3.036 |
| se2loftr | 0.004 | 0.010 | 0.021 | 0.036 | 0.061 | 0.080 | 15.14 | 2.047 |
| steerers | 0.006 | 0.013 | 0.021 | 0.033 | 0.052 | 0.068 | 7.86 | 1.712 |
| matchanything-eloftr | 0.003 | 0.006 | 0.007 | 0.014 | 0.025 | 0.033 | 18.06 | 2.041 |
| rdd | 0.002 | 0.002 | 0.008 | 0.014 | 0.023 | 0.029 | 4.26 | 2.992 |
| xoftr | 0.002 | 0.005 | 0.011 | 0.014 | 0.022 | 0.024 | **19.71** | 0.669 |
| rdd-star | 0.002 | 0.004 | 0.008 | 0.011 | 0.022 | 0.030 | 1.63 | 3.279 |

### Metric localization (PnP), AerialMegaDepth

#### Normal set: camera center error

345 pairs, scenes 0001, 0003, 0005, 0015. ∗ pair/s: mean over scenes 0003, 0005, 0015.

| Matcher | AUC@0.5 m | AUC@1° m | AUC@2° m | AUC@3° m | AUC@5° m | AUC@10° m | AUC@15° m | AUC@30° m | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.583** | **0.789** | **0.894** | **0.930** | **0.958** | **0.979** | **0.986** | **0.993** | 1.33∗ | 7.21 |
| romav2 (640, no HR) | **0.525** | **0.748** | **0.874** | **0.916** | **0.950** | **0.975** | **0.983** | **0.992** | 3.69∗ | 3.78 |
| romav2 (512, no HR) | **0.506** | **0.732** | **0.866** | **0.911** | **0.946** | **0.973** | **0.982** | **0.991** | 5.54∗ | 2.99 |
| gim-dkm | 0.428 | 0.683 | 0.841 | 0.894 | 0.936 | 0.968 | 0.979 | 0.989 | 0.17 | 12.79 |
| matchanything-roma | 0.342 | 0.575 | 0.766 | 0.842 | 0.905 | 0.951 | 0.966 | 0.982 | 1.57 | 4.29 |
| roma | 0.342 | 0.510 | 0.650 | 0.712 | 0.769 | 0.823 | 0.845 | 0.868 | 1.04 | 4.26 |
| steerers | 0.199 | 0.446 | 0.680 | 0.774 | 0.856 | 0.918 | 0.942 | 0.965 | 10.21 | 0.58 |
| loma | 0.153 | 0.382 | 0.634 | 0.748 | 0.845 | 0.922 | 0.948 | 0.974 | 5.82 | 1.42 |
| loma-r | 0.132 | 0.361 | 0.631 | 0.751 | 0.850 | 0.925 | 0.950 | 0.975 | 5.84 | 1.42 |
| master | 0.100 | 0.268 | 0.508 | 0.643 | 0.778 | 0.886 | 0.922 | 0.958 | 1.76 | 3.19 |
| ufm | 0.090 | 0.244 | 0.476 | 0.606 | 0.743 | 0.865 | 0.908 | 0.954 | 5.30 | 2.80 |
| gim-lightglue | 0.056 | 0.178 | 0.394 | 0.534 | 0.695 | 0.841 | 0.892 | 0.943 | 17.96 | 0.34 |
| matchanything-eloftr | 0.067 | 0.166 | 0.311 | 0.397 | 0.498 | 0.610 | 0.663 | 0.725 | **18.71** | 0.91 |
| se2loftr | 0.058 | 0.151 | 0.308 | 0.419 | 0.570 | 0.749 | 0.825 | 0.908 | 14.53 | 0.91 |
| eloftr | 0.059 | 0.121 | 0.180 | 0.210 | 0.244 | 0.278 | 0.291 | 0.309 | **24.43** | 0.86 |
| rdd-lightglue | 0.046 | 0.109 | 0.183 | 0.225 | 0.266 | 0.303 | 0.317 | 0.334 | 3.45 | 3.05 |
| xoftr | 0.048 | 0.095 | 0.143 | 0.165 | 0.186 | 0.205 | 0.213 | 0.224 | **18.15** | 1.91 |
| rdd | 0.026 | 0.067 | 0.127 | 0.158 | 0.189 | 0.218 | 0.230 | 0.247 | 4.18 | 3.01 |
| rdd-star | 0.013 | 0.041 | 0.087 | 0.118 | 0.151 | 0.187 | 0.202 | 0.226 | 1.95 | 3.32 |

#### Normal set: ground projection error

345 pairs, scenes 0001, 0003, 0005, 0015. ∗ pair/s: mean over scenes 0003, 0005, 0015.

| Matcher | AUC@0.5 m | AUC@1° m | AUC@2° m | AUC@3° m | AUC@5° m | AUC@10° m | AUC@15° m | AUC@30° m | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.687** | **0.844** | **0.922** | **0.948** | **0.969** | **0.984** | **0.990** | **0.995** | 1.33∗ | 7.21 |
| romav2 (640, no HR) | **0.673** | **0.836** | **0.918** | **0.945** | **0.967** | **0.984** | **0.989** | **0.995** | 3.69∗ | 3.78 |
| romav2 (512, no HR) | **0.668** | **0.834** | **0.917** | **0.945** | **0.967** | **0.983** | **0.989** | **0.994** | 5.54∗ | 2.99 |
| gim-dkm | 0.629 | 0.814 | 0.907 | **0.938** | **0.963** | **0.981** | **0.988** | **0.994** | 0.17 | 12.79 |
| matchanything-roma | 0.541 | 0.755 | 0.875 | 0.916 | 0.948 | 0.973 | 0.981 | **0.989** | 1.57 | 4.29 |
| steerers | 0.448 | 0.691 | 0.832 | 0.884 | 0.925 | 0.957 | 0.967 | 0.978 | 10.21 | 0.58 |
| roma | 0.489 | 0.657 | 0.761 | 0.801 | 0.834 | 0.862 | 0.873 | 0.887 | 1.04 | 4.26 |
| loma-r | 0.239 | 0.536 | 0.760 | 0.839 | 0.903 | 0.952 | 0.968 | 0.984 | 5.84 | 1.42 |
| loma | 0.221 | 0.520 | 0.750 | 0.832 | 0.898 | 0.949 | 0.966 | 0.983 | 5.82 | 1.42 |
| gim-lightglue | 0.232 | 0.496 | 0.715 | 0.804 | 0.879 | 0.937 | 0.956 | 0.975 | 17.96 | 0.34 |
| master | 0.219 | 0.494 | 0.719 | 0.808 | 0.882 | 0.938 | 0.957 | 0.976 | 1.76 | 3.19 |
| ufm | 0.174 | 0.410 | 0.656 | 0.763 | 0.854 | 0.926 | 0.951 | 0.975 | 5.30 | 2.80 |
| matchanything-eloftr | 0.187 | 0.354 | 0.501 | 0.569 | 0.637 | 0.708 | 0.736 | 0.770 | **18.71** | 0.91 |
| se2loftr | 0.154 | 0.341 | 0.572 | 0.686 | 0.796 | 0.893 | 0.927 | 0.961 | 14.53 | 0.91 |
| eloftr | 0.133 | 0.198 | 0.249 | 0.270 | 0.290 | 0.308 | 0.315 | 0.327 | **24.43** | 0.86 |
| rdd-lightglue | 0.076 | 0.155 | 0.234 | 0.269 | 0.299 | 0.322 | 0.331 | 0.339 | 3.45 | 3.05 |
| xoftr | 0.113 | 0.154 | 0.186 | 0.199 | 0.211 | 0.219 | 0.223 | 0.227 | **18.15** | 1.91 |
| rdd | 0.056 | 0.115 | 0.171 | 0.197 | 0.220 | 0.242 | 0.251 | 0.260 | 4.18 | 3.01 |
| rdd-star | 0.034 | 0.084 | 0.140 | 0.167 | 0.194 | 0.221 | 0.234 | 0.250 | 1.95 | 3.32 |

#### Normal set: absolute rotation error

345 pairs, scenes 0001, 0003, 0005, 0015. ∗ pair/s: mean over scenes 0003, 0005, 0015.

| Matcher | AUC@1° | AUC@2° | AUC@3° | AUC@5° | AUC@10° | AUC@15° | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.955** | **0.977** | **0.985** | **0.991** | **0.995** | **0.997** | 1.33∗ | 7.21 |
| romav2 (640, no HR) | **0.943** | **0.972** | **0.981** | **0.989** | **0.994** | **0.996** | 3.69∗ | 3.78 |
| romav2 (512, no HR) | **0.941** | **0.971** | **0.980** | **0.988** | **0.994** | **0.996** | 5.54∗ | 2.99 |
| gim-dkm | 0.927 | 0.963 | 0.976 | 0.985 | **0.993** | **0.995** | 0.17 | 12.79 |
| matchanything-roma | 0.884 | 0.941 | 0.960 | 0.975 | 0.986 | 0.990 | 1.57 | 4.29 |
| loma-r | 0.816 | 0.908 | 0.939 | 0.963 | 0.982 | 0.988 | 5.84 | 1.42 |
| loma | 0.814 | 0.906 | 0.938 | 0.963 | 0.981 | 0.988 | 5.82 | 1.42 |
| steerers | 0.820 | 0.901 | 0.931 | 0.954 | 0.971 | 0.977 | 10.21 | 0.58 |
| master | 0.724 | 0.856 | 0.900 | 0.939 | 0.967 | 0.976 | 1.76 | 3.19 |
| ufm | 0.673 | 0.827 | 0.882 | 0.929 | 0.965 | 0.976 | 5.30 | 2.80 |
| gim-lightglue | 0.633 | 0.807 | 0.870 | 0.920 | 0.957 | 0.970 | 17.96 | 0.34 |
| se2loftr | 0.487 | 0.703 | 0.792 | 0.871 | 0.933 | 0.954 | 14.53 | 0.91 |
| roma | 0.745 | 0.810 | 0.836 | 0.858 | 0.877 | 0.883 | 1.04 | 4.26 |
| matchanything-eloftr | 0.458 | 0.581 | 0.638 | 0.692 | 0.740 | 0.758 | **18.71** | 0.91 |
| rdd-lightglue | 0.257 | 0.296 | 0.310 | 0.326 | 0.337 | 0.340 | 3.45 | 3.05 |
| eloftr | 0.226 | 0.266 | 0.284 | 0.300 | 0.314 | 0.321 | **24.43** | 0.86 |
| rdd | 0.176 | 0.210 | 0.225 | 0.240 | 0.254 | 0.259 | 4.18 | 3.01 |
| xoftr | 0.178 | 0.200 | 0.208 | 0.216 | 0.223 | 0.225 | **18.15** | 1.91 |
| rdd-star | 0.138 | 0.180 | 0.198 | 0.214 | 0.236 | 0.246 | 1.95 | 3.32 |

#### Hard set: camera center error

222 pairs, scenes 0001, 0003, 0005, 0015.

| Matcher | AUC@0.5 m | AUC@1° m | AUC@2° m | AUC@3° m | AUC@5° m | AUC@10° m | AUC@15° m | AUC@30° m | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.468** | **0.671** | **0.821** | **0.880** | **0.925** | **0.960** | **0.971** | **0.983** | 1.33 | 7.21 |
| romav2 (640, no HR) | **0.417** | **0.624** | **0.779** | **0.839** | **0.895** | **0.942** | **0.960** | **0.977** | 3.71 | 3.78 |
| romav2 (512, no HR) | **0.376** | **0.603** | **0.764** | **0.832** | **0.893** | **0.938** | **0.955** | **0.975** | 5.59 | 2.99 |
| gim-dkm | 0.328 | 0.559 | 0.737 | 0.808 | 0.869 | 0.924 | 0.943 | 0.961 | 0.17 | 12.79 |
| matchanything-roma | 0.203 | 0.379 | 0.549 | 0.628 | 0.704 | 0.774 | 0.804 | 0.833 | 1.61 | 4.29 |
| roma | 0.233 | 0.364 | 0.477 | 0.530 | 0.581 | 0.635 | 0.657 | 0.681 | 1.04 | 4.26 |
| minima-roma | 0.197 | 0.321 | 0.419 | 0.458 | 0.492 | 0.530 | 0.544 | 0.561 | 0.65 | 7.00 |
| loma | 0.096 | 0.282 | 0.482 | 0.591 | 0.706 | 0.816 | 0.859 | 0.908 | 5.87 | 1.42 |
| loma-r | 0.094 | 0.265 | 0.478 | 0.582 | 0.700 | 0.821 | 0.866 | 0.917 | 5.89 | 1.42 |
| steerers | 0.065 | 0.172 | 0.324 | 0.403 | 0.483 | 0.569 | 0.609 | 0.658 | 10.31 | 0.58 |
| master | 0.041 | 0.137 | 0.308 | 0.418 | 0.540 | 0.652 | 0.692 | 0.741 | 1.70 | 3.19 |
| gim-lightglue | 0.031 | 0.096 | 0.242 | 0.344 | 0.458 | 0.584 | 0.639 | 0.705 | 18.11 | 0.34 |
| ufm | 0.028 | 0.094 | 0.243 | 0.351 | 0.484 | 0.648 | 0.720 | 0.813 | 5.36 | 2.80 |
| se2loftr | 0.013 | 0.066 | 0.172 | 0.252 | 0.361 | 0.488 | 0.552 | 0.639 | 15.29 | 0.91 |
| matchanything-eloftr | 0.019 | 0.045 | 0.088 | 0.117 | 0.149 | 0.181 | 0.200 | 0.224 | **19.04** | 0.91 |
| eloftr | 0.016 | 0.042 | 0.070 | 0.085 | 0.099 | 0.113 | 0.122 | 0.134 | **24.80** | 0.86 |
| rdd-lightglue | 0.009 | 0.040 | 0.082 | 0.100 | 0.124 | 0.146 | 0.159 | 0.176 | 3.49 | 3.05 |
| rdd | 0.007 | 0.017 | 0.039 | 0.051 | 0.064 | 0.084 | 0.094 | 0.106 | 4.20 | 3.01 |
| xoftr | 0.006 | 0.016 | 0.028 | 0.034 | 0.042 | 0.048 | 0.052 | 0.055 | **19.24** | 0.82 |
| rdd-star | 0.000 | 0.006 | 0.017 | 0.028 | 0.047 | 0.069 | 0.081 | 0.097 | 2.49 | 3.32 |

#### Hard set: ground projection error

222 pairs, scenes 0001, 0003, 0005, 0015.

| Matcher | AUC@0.5 m | AUC@1° m | AUC@2° m | AUC@3° m | AUC@5° m | AUC@10° m | AUC@15° m | AUC@30° m | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.494** | **0.712** | **0.850** | **0.898** | **0.936** | **0.965** | **0.975** | **0.984** | 1.33 | 7.21 |
| romav2 (640, no HR) | **0.466** | **0.673** | **0.805** | **0.861** | **0.910** | **0.953** | **0.967** | **0.980** | 3.71 | 3.78 |
| romav2 (512, no HR) | **0.462** | **0.672** | **0.799** | **0.860** | **0.909** | **0.953** | **0.967** | **0.980** | 5.59 | 2.99 |
| gim-dkm | 0.398 | 0.628 | 0.776 | 0.839 | 0.889 | **0.932** | **0.947** | **0.964** | 0.17 | 12.79 |
| matchanything-roma | 0.293 | 0.489 | 0.632 | 0.691 | 0.748 | 0.803 | 0.825 | 0.847 | 1.61 | 4.29 |
| roma | 0.267 | 0.414 | 0.523 | 0.567 | 0.614 | 0.656 | 0.671 | 0.688 | 1.04 | 4.26 |
| loma-r | 0.150 | 0.378 | 0.567 | 0.663 | 0.765 | 0.856 | 0.889 | 0.929 | 5.89 | 1.42 |
| loma | 0.149 | 0.371 | 0.571 | 0.668 | 0.760 | 0.849 | 0.884 | 0.919 | 5.87 | 1.42 |
| minima-roma | 0.235 | 0.359 | 0.446 | 0.480 | 0.508 | 0.539 | 0.550 | 0.565 | 0.65 | 7.00 |
| steerers | 0.144 | 0.302 | 0.427 | 0.486 | 0.547 | 0.610 | 0.641 | 0.678 | 10.31 | 0.58 |
| master | 0.061 | 0.225 | 0.417 | 0.514 | 0.608 | 0.693 | 0.726 | 0.761 | 1.70 | 3.19 |
| gim-lightglue | 0.076 | 0.223 | 0.382 | 0.468 | 0.560 | 0.648 | 0.683 | 0.734 | 18.11 | 0.34 |
| ufm | 0.041 | 0.188 | 0.385 | 0.488 | 0.595 | 0.715 | 0.767 | 0.843 | 5.36 | 2.80 |
| se2loftr | 0.033 | 0.147 | 0.289 | 0.371 | 0.464 | 0.573 | 0.624 | 0.682 | 15.29 | 0.91 |
| matchanything-eloftr | 0.032 | 0.077 | 0.132 | 0.158 | 0.184 | 0.211 | 0.224 | 0.237 | **19.04** | 0.91 |
| eloftr | 0.036 | 0.064 | 0.091 | 0.101 | 0.110 | 0.124 | 0.132 | 0.140 | **24.80** | 0.86 |
| rdd-lightglue | 0.023 | 0.061 | 0.099 | 0.119 | 0.138 | 0.160 | 0.170 | 0.182 | 3.49 | 3.05 |
| xoftr | 0.013 | 0.027 | 0.040 | 0.045 | 0.048 | 0.053 | 0.055 | 0.057 | **19.24** | 0.82 |
| rdd | 0.010 | 0.025 | 0.050 | 0.062 | 0.079 | 0.095 | 0.102 | 0.111 | 4.20 | 3.01 |
| rdd-star | 0.002 | 0.012 | 0.029 | 0.043 | 0.060 | 0.081 | 0.090 | 0.103 | 2.49 | 3.32 |

#### Hard set: absolute rotation error

222 pairs, scenes 0001, 0003, 0005, 0015.

| Matcher | AUC@1° | AUC@2° | AUC@3° | AUC@5° | AUC@10° | AUC@15° | pair/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| romav2 (800 + 1024 HR) | **0.897** | **0.945** | **0.962** | **0.975** | **0.984** | **0.988** | 1.33 | 7.21 |
| romav2 (640, no HR) | **0.857** | **0.923** | **0.947** | **0.966** | **0.980** | **0.985** | 3.71 | 3.78 |
| romav2 (512, no HR) | **0.852** | **0.918** | **0.942** | **0.964** | **0.979** | **0.984** | 5.59 | 2.99 |
| gim-dkm | 0.831 | 0.898 | 0.927 | 0.948 | 0.964 | 0.969 | 0.17 | 12.79 |
| loma-r | 0.606 | 0.762 | 0.822 | 0.878 | 0.923 | 0.938 | 5.89 | 1.42 |
| loma | 0.608 | 0.758 | 0.819 | 0.874 | 0.916 | 0.930 | 5.87 | 1.42 |
| matchanything-roma | 0.645 | 0.738 | 0.776 | 0.809 | 0.839 | 0.849 | 1.61 | 4.29 |
| ufm | 0.354 | 0.548 | 0.638 | 0.732 | 0.820 | 0.858 | 5.36 | 2.80 |
| master | 0.443 | 0.597 | 0.656 | 0.704 | 0.752 | 0.770 | 1.70 | 3.19 |
| roma | 0.540 | 0.602 | 0.630 | 0.655 | 0.680 | 0.692 | 1.04 | 4.26 |
| gim-lightglue | 0.354 | 0.513 | 0.579 | 0.645 | 0.715 | 0.741 | 18.11 | 0.34 |
| steerers | 0.402 | 0.513 | 0.567 | 0.620 | 0.664 | 0.683 | 10.31 | 0.58 |
| se2loftr | 0.243 | 0.400 | 0.477 | 0.565 | 0.650 | 0.684 | 15.29 | 0.91 |
| minima-roma | 0.460 | 0.504 | 0.522 | 0.539 | 0.556 | 0.565 | 0.65 | 7.00 |
| matchanything-eloftr | 0.117 | 0.161 | 0.181 | 0.205 | 0.225 | 0.234 | **19.04** | 0.91 |
| rdd-lightglue | 0.106 | 0.135 | 0.150 | 0.166 | 0.179 | 0.186 | 3.49 | 3.05 |
| eloftr | 0.086 | 0.103 | 0.111 | 0.123 | 0.136 | 0.141 | **24.80** | 0.86 |
| rdd | 0.046 | 0.068 | 0.083 | 0.095 | 0.107 | 0.112 | 4.20 | 3.01 |
| rdd-star | 0.028 | 0.053 | 0.068 | 0.083 | 0.097 | 0.104 | 2.49 | 3.32 |
| xoftr | 0.037 | 0.046 | 0.050 | 0.053 | 0.056 | 0.059 | **19.24** | 0.82 |

---

## Evaluated matchers

| Type | Matchers |
|---|---|
| Dense | RoMa v2, RoMa, GIM-DKM, MatchAnything-RoMa, MINIMA-RoMa, UFM, MASt3R (`master`) |
| Semi-dense | ELoFTR, MatchAnything-ELoFTR, Se2-LoFTR, XoFTR, RDD* (`rdd-latest-star`) |
| Sparse | LoMa, LoMa-R, GIM-LightGlue, Steerers, RDD (`rdd-latest`), RDD + LightGlue (`rdd-latest-lightglue`) |

Names in parentheses are the vismatch identifiers where they differ from the matcher name.

---

## Reference results

`reference_results/` holds the per-scene CSVs behind the reported tables. Each row is one pair.

| Folder | Content |
|---|---|
| `aerialmegadepth/relative_pose/` | relative pose, normal (`p20`) and hard sets, all matchers |
| `aerialmegadepth/pnp/runs/` | PnP step 1, per set, scene and matcher |
| `aerialmegadepth/pnp/ground_error/` | PnP step 2, ground projection error per pair and its AUC |
| `blendedmvs/hard/` | BlendedMVS hard set, all matchers |

---

## vismatch modifications

The Dockerfile applies these changes on top of vismatch commit `18fc570`:

| File | Change |
|---|---|
| `vismatch/__init__.py` | registers `loma`, `loma-r`, `rdd-latest`, `rdd-latest-star`, `rdd-latest-lightglue`; puts `Se2_LoFTR` and `XoFTR` on `sys.path` |
| `vismatch/im_models/loma.py` | LoMa / LoMa-R wrapper adapted to the 6-output matcher interface of this vismatch version |
| `vismatch/im_models/rdd_latest.py` | wrapper for the latest official RDD code and weights (location set by `RDD_LATEST_DIR`) |
| `vismatch/im_models/romav2.py` | RoMa v2 resolution set explicitly (512, no HR) |
| `vismatch/im_models/se2loftr.py`, `xoftr.py` | import from the renamed packages below |
| `third_party/Se2_LoFTR/src`, `third_party/XoFTR/src` | renamed to `se2loftr_src` and `xoftr_src` during the build, with the Se2-LoFTR configs updated, to avoid the `src` name collision between the two; file contents unchanged |

---

## References

If you use the datasets, please cite the original papers:

- K. Vuong, A. Ghosh, D. Ramanan, S. Narasimhan, S. Tulsiani. *AerialMegaDepth: Learning Aerial-Ground
  Reconstruction and View Synthesis.* CVPR 2025. [Project](https://aerial-megadepth.github.io) ·
  [Code and data](https://github.com/kvuong2711/aerial-megadepth)
- Y. Yao, Z. Luo, S. Li, J. Zhang, Y. Ren, L. Zhou, T. Fang, L. Quan. *BlendedMVS: A Large-scale Dataset
  for Generalized Multi-view Stereo Networks.* CVPR 2020. [Code and data](https://github.com/YoYo000/BlendedMVS)
  (licensed under CC BY 4.0)

```bibtex
@InProceedings{Vuong_2025_CVPR,
  author    = {Vuong, Khiem and Ghosh, Anurag and Ramanan, Deva and Narasimhan, Srinivasa and Tulsiani, Shubham},
  title     = {AerialMegaDepth: Learning Aerial-Ground Reconstruction and View Synthesis},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  pages     = {21674-21684}
}

@InProceedings{Yao_2020_CVPR,
  author    = {Yao, Yao and Luo, Zixin and Li, Shiwei and Zhang, Jingyang and Ren, Yufan and Zhou, Lei and Fang, Tian and Quan, Long},
  title     = {BlendedMVS: A Large-Scale Dataset for Generalized Multi-View Stereo Networks},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}
```

## Acknowledgements

All matchers are run through [vismatch](https://github.com/gmberton/vismatch); the original code and papers
of the individual matchers are credited there and should be cited when using a matcher's results. LoMa and RDD are used from
their official repositories ([LoMa](https://github.com/davnords/LoMa), [RDD](https://github.com/xtcpete/rdd)),
and relative pose estimation uses [poselib](https://github.com/PoseLib/PoseLib). Third-party code keeps its
original license.
