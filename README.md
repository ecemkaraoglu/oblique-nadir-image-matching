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
- [Evaluated matchers](#evaluated-matchers)
- [Reference results](#reference-results)
- [vismatch modifications](#vismatch-modifications)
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

## Acknowledgements

This work builds on [vismatch](https://github.com/gmberton/vismatch) and the matchers it wraps,
[LoMa](https://github.com/davnords/LoMa), [RDD](https://github.com/xtcpete/rdd),
[poselib](https://github.com/PoseLib/PoseLib), and the
[AerialMegaDepth](https://github.com/kvuong2711/aerial-megadepth) and
[BlendedMVS](https://github.com/YoYo000/BlendedMVS) datasets. Third-party code keeps its original license.
