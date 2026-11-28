import argparse
import csv
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def pose_auc(errors, thresholds):
    errors = np.array(errors, dtype=float)
    errors[errors < 0] = 1e6

    sort_idx = np.argsort(errors)
    errors = errors[sort_idx]
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0., errors]
    recall = np.r_[0., recall]
    aucs = []
    for t in thresholds:
        last_index = np.searchsorted(errors, t)
        r = np.r_[recall[:last_index], recall[last_index - 1]]
        e = np.r_[errors[:last_index], t]
        aucs.append(float(np.trapezoid(r, x=e) / t))
    return aucs


def parse_images_txt(images_file):
    poses = {}
    content_idx = 0
    with open(images_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            content_idx += 1
            if content_idx % 2 == 1:
                parts = line.split()
                image_name = " ".join(parts[9:])
                poses[image_name] = {
                    "qw": float(parts[1]), "qx": float(parts[2]),
                    "qy": float(parts[3]), "qz": float(parts[4]),
                    "tx": float(parts[5]), "ty": float(parts[6]),
                    "tz": float(parts[7]), "camera_id": int(parts[8]),
                }
    return poses


def parse_cameras_txt(cameras_file):
    cameras = {}
    with open(cameras_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cameras[int(parts[0])] = {
                "model": parts[1], "width": int(parts[2]),
                "height": int(parts[3]),
                "params": [float(x) for x in parts[4:]],
            }
    return cameras


def build_K(camera, resize):
    params = camera["params"]
    W, H = camera["width"], camera["height"]
    sx = resize / W
    sy = resize / H
    if camera["model"] == "SIMPLE_PINHOLE":
        f, cx, cy = params[0], params[1], params[2]
        fx = fy = f
    elif camera["model"] == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    elif camera["model"] in ("SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = params[0], params[1], params[2]
        fx = fy = f
    else:
        f, cx, cy = params[0], W / 2, H / 2
        fx = fy = f
    return np.array([
        [fx * sx,        0, cx * sx],
        [0,        fy * sy, cy * sy],
        [0,              0,       1],
    ], dtype=np.float64)


def quat_to_rotmat(qw, qx, qy, qz):
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx**2+qz**2),   2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),     2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
    ])


def angle_error_mat(R1, R2):
    cos = (np.trace(np.dot(R1.T, R2)) - 1) / 2
    cos = np.clip(cos, -1., 1.)
    return float(np.rad2deg(np.abs(np.arccos(cos))))


def angle_error_vec(v1, v2):
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def get_relative_pose(pose0, pose1):
    R0 = quat_to_rotmat(pose0["qw"], pose0["qx"], pose0["qy"], pose0["qz"])
    R1 = quat_to_rotmat(pose1["qw"], pose1["qx"], pose1["qy"], pose1["qz"])
    t0 = np.array([pose0["tx"], pose0["ty"], pose0["tz"]])
    t1 = np.array([pose1["tx"], pose1["ty"], pose1["tz"]])
    R_rel = R1 @ R0.T
    t_rel = t1 - R_rel @ t0
    norm = np.linalg.norm(t_rel)
    if norm < 1e-8:
        return None, None
    t_dir = t_rel / norm
    return R_rel, t_dir


def estimate_pose_poselib(kpts0, kpts1, K0, K1):
    try:
        import poselib
        if len(kpts0) < 5:
            return None, None, 0
        cam0 = {"model": "PINHOLE", "width": 1, "height": 1,
                "params": [K0[0,0], K0[1,1], K0[0,2], K0[1,2]]}
        cam1 = {"model": "PINHOLE", "width": 1, "height": 1,
                "params": [K1[0,0], K1[1,1], K1[0,2], K1[1,2]]}
        M, info = poselib.estimate_relative_pose(
            kpts0.astype(np.float64), kpts1.astype(np.float64),
            cam0, cam1,
            {"max_epipolar_error": 1.0, "success_prob": 0.9999,
             "min_iterations": 50, "max_iterations": 10000},
        )
        n_inliers = int(np.sum(info["inliers"]))
        if n_inliers < 5:
            return None, None, n_inliers
        return np.array(M.R), np.array(M.t).flatten(), n_inliers
    except Exception:
        traceback.print_exc()
        return None, None, 0


def process_pair(matcher, img0_path, img1_path, K0, K1, R_gt, t_gt, resize,
                 device):
    try:
        img0 = matcher.load_image(str(img0_path), resize=resize)
        img1 = matcher.load_image(str(img1_path), resize=resize)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = matcher(img0, img1)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        kpts0 = result["matched_kpts0"]
        kpts1 = result["matched_kpts1"]
        if isinstance(kpts0, torch.Tensor):
            kpts0 = kpts0.cpu().numpy()
        if isinstance(kpts1, torch.Tensor):
            kpts1 = kpts1.cpu().numpy()
        kpts0 = np.asarray(kpts0, dtype=np.float64).reshape(-1, 2)
        kpts1 = np.asarray(kpts1, dtype=np.float64).reshape(-1, 2)

        n_matches = len(kpts0)
        if n_matches == 0:
            return {"num_matches": 0, "time_sec": elapsed,
                    "rot_err": -1.0, "trans_err": -1.0, "pose_err": -1.0}

        R_est, t_est, n_inliers = estimate_pose_poselib(kpts0, kpts1, K0, K1)

        if R_est is not None and R_gt is not None:
            error_R = angle_error_mat(R_gt, R_est)
            error_t = angle_error_vec(t_gt, t_est)
            error_t = min(error_t, 180.0 - error_t)
            pose_err = max(error_R, error_t)
        else:
            error_R = error_t = pose_err = -1.0

        return {
            "num_matches":  n_matches,
            "time_sec":     elapsed,
            "rot_err":      error_R,
            "trans_err":    error_t,
            "pose_err":     pose_err,
        }
    except Exception:
        traceback.print_exc()
        return {"num_matches": -1, "time_sec": -1.0,
                "rot_err": -1.0, "trans_err": -1.0, "pose_err": -1.0}


AUC_THRESHOLDS = [1, 2, 3, 5, 10, 15]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_csv",  type=str, default="selected_pairs_covis.csv")
    parser.add_argument("--images_dir", type=str, required=True)
    parser.add_argument("--sparse_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--output_csv", type=str, default="results_auc.csv",
                        help="Output CSV filename (use a separate name to avoid "
                             "overwriting an existing results file).")
    parser.add_argument("--scene",      type=str, default="",
                        help="Scene id for the summary header (optional label).")
    parser.add_argument("--resize",     type=int, default=512)
    parser.add_argument("--matchers",   nargs="+",
                        default=["roma", "master", "superpoint-lightglue",
                                 "eloftr", "se2loftr", "xoftr"])
    parser.add_argument("--max_pairs",  type=int, default=50)
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")

    images_dir = Path(args.images_dir)
    sparse_dir = Path(args.sparse_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device     : {args.device}")
    print(f"Images dir : {images_dir}")
    print(f"Sparse dir : {sparse_dir}")
    print(f"Matchers   : {args.matchers}")
    print(f"Resize     : {args.resize}")
    print(f"AUC protocol: SuperGlue official (trapezoid, thresholds={AUC_THRESHOLDS})")
    print(f"Pose estimator: poselib")
    print()

    print("Loading ground truth ...")
    all_poses   = parse_images_txt(sparse_dir / "images.txt")
    all_cameras = parse_cameras_txt(sparse_dir / "cameras.txt")
    print(f"  {len(all_poses)} poses, {len(all_cameras)} cameras\n")

    pairs = []
    total_in_csv = 0
    with open(args.pairs_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_in_csv += 1
            if len(pairs) < args.max_pairs:
                pairs.append(row)
    print(f"Loaded {len(pairs)} pairs")
    if total_in_csv > len(pairs):
        print(f"WARNING: {args.pairs_csv} holds {total_in_csv} pairs but only "
              f"{len(pairs)} were loaded (--max_pairs={args.max_pairs}).")
        print("         Raise --max_pairs to benchmark the whole set.")
    print()

    gt_data = []
    skipped = 0
    for pair in pairs:
        n0, n1 = pair["img_oblique"], pair["img_nadir"]
        if n0 not in all_poses or n1 not in all_poses:
            gt_data.append(None)
            skipped += 1
            continue
        p0, p1 = all_poses[n0], all_poses[n1]
        K0 = build_K(all_cameras[p0["camera_id"]], args.resize)
        K1 = build_K(all_cameras[p1["camera_id"]], args.resize)
        R_rel, t_dir = get_relative_pose(p0, p1)
        gt_data.append((R_rel, t_dir, K0, K1))
    if skipped:
        print(f"WARNING: {skipped} pairs missing from GT\n")

    def pair_get(pair, key):
        return pair.get(key, "")

    results_path = output_dir / args.output_csv
    fieldnames = [
        "matcher", "pair_idx", "img_oblique", "img_nadir",
        "tilt_oblique", "tilt_nadir", "view_angle", "relative_angle",
        "parallax_angle", "covis_score", "shared_pts", "distance",
        "num_matches", "time_sec",
        "rot_err", "trans_err", "pose_err", "gpu_mem_gb",
    ]
    results_file = open(results_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(results_file, fieldnames=fieldnames)
    writer.writeheader()

    from vismatch import get_matcher
    from vismatch.utils import disable_xformers
    all_summary = {}

    for matcher_name in args.matchers:
        print("=" * 72)
        print(f"  Matcher: {matcher_name}")
        print("=" * 72)

        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        print("  Loading model ...", end=" ", flush=True)
        try:
            extra_kwargs = {}
            if matcher_name == "affine-steerers":
                extra_kwargs["steerer_type"] = "equi_B"
            matcher = get_matcher(matcher_name, device=args.device,
                                  **extra_kwargs)
            if args.device == "cuda":
                disable_xformers()
            print("done")
        except Exception:
            print("FAILED, skipping.")
            traceback.print_exc()
            continue

        matcher_rows = []
        pair_times   = []

        for idx, (pair, gt) in enumerate(zip(pairs, gt_data)):
            img0_path = images_dir / pair["img_oblique"]
            img1_path = images_dir / pair["img_nadir"]

            if not img0_path.exists() or not img1_path.exists() or gt is None:
                print(f"  [{idx+1:3d}/{len(pairs)}] SKIP")
                continue

            R_gt, t_gt, K0, K1 = gt
            metrics = process_pair(
                matcher, img0_path, img1_path, K0, K1, R_gt, t_gt,
                args.resize, args.device)

            metrics_csv = dict(metrics)
            if isinstance(metrics_csv.get("time_sec"), float):
                metrics_csv["time_sec"] = round(metrics_csv["time_sec"], 4)
            for k in ("rot_err", "trans_err", "pose_err"):
                if isinstance(metrics_csv.get(k), float):
                    metrics_csv[k] = round(metrics_csv[k], 4)

            pair_gpu_gb = (torch.cuda.max_memory_allocated() / 1024**3
                           if args.device == "cuda" else 0.0)
            row = {"matcher": matcher_name, "pair_idx": idx,
                   "img_oblique": pair["img_oblique"],
                   "img_nadir": pair["img_nadir"],
                   "tilt_oblique": pair_get(pair, "tilt_oblique"),
                   "tilt_nadir": pair_get(pair, "tilt_nadir"),
                   "view_angle": pair_get(pair, "view_angle"),
                   "relative_angle": pair_get(pair, "relative_angle"),
                   "parallax_angle": pair_get(pair, "parallax_angle"),
                   "covis_score": pair_get(pair, "covis_score"),
                   "shared_pts": pair_get(pair, "shared_pts"),
                   "distance": pair_get(pair, "distance"),
                   "gpu_mem_gb": round(pair_gpu_gb, 4),
                   **metrics_csv}
            writer.writerow(row)
            results_file.flush()
            matcher_rows.append(metrics)
            if metrics["time_sec"] > 0:
                pair_times.append(metrics["time_sec"])

            pose_str = (
                f"rot={metrics['rot_err']:6.1f}  trans={metrics['trans_err']:6.1f}  "
                f"pose={metrics['pose_err']:6.1f}"
                if metrics["pose_err"] >= 0 else "pose=FAIL"
            )
            print(f"  [{idx+1:3d}/{len(pairs)}] "
                  f"m={metrics['num_matches']:5d}  t={metrics['time_sec']:.2f}s  "
                  f"{pose_str}")

        gpu_mem_gb = 0.0
        if args.device == "cuda":
            gpu_mem_gb = torch.cuda.max_memory_allocated() / 1024**3

        all_summary[matcher_name] = {
            "rows": matcher_rows, "pair_times": pair_times,
            "gpu_mem_gb": gpu_mem_gb}

        del matcher
        if args.device == "cuda":
            torch.cuda.empty_cache()

    results_file.close()

    auc_cols = [f"AUC@{t}" for t in AUC_THRESHOLDS]
    header = (f"  {'Matcher':<26} {'#ok':>4} "
              + "".join(f" {c:>7}" for c in auc_cols)
              + f" {'pair/s':>7} {'GPU(GB)':>8}")
    sep = "-" * len(header)

    scene_label = f" - Scene {args.scene}" if args.scene else ""
    print("\n" + "=" * len(header))
    print(f"  FINAL SUMMARY - AerialMegaDepth{scene_label}")
    print(f"  AUC: SuperGlue official protocol (trapezoid integral, "
          f"thresholds {AUC_THRESHOLDS})")
    print("  Pose: poselib USAC_MAGSAC + trans ambiguity fix (min(e, 180-e))")
    print("=" * len(header))
    print(header)
    print(sep)

    for mname, info in all_summary.items():
        rows = info["rows"]
        valid = [r for r in rows if r["num_matches"] >= 0]
        if not valid:
            print(f"  {mname:<26} {'N/A':>4}")
            continue

        pose_errors = [r["pose_err"] for r in valid]
        aucs = pose_auc(pose_errors, AUC_THRESHOLDS)
        rot_errors = [r["rot_err"] for r in valid]
        aucs_rot = pose_auc(rot_errors, AUC_THRESHOLDS)
        avg_time    = np.mean(info["pair_times"]) if info["pair_times"] else -1.0
        throughput  = (1.0 / avg_time) if avg_time > 0 else -1.0
        gpu_gb      = info["gpu_mem_gb"]

        auc_str = "".join(f" {a:>7.3f}" for a in aucs)
        auc_rot_str = "".join(f" {a:>7.3f}" for a in aucs_rot)
        print(f"  {mname:<26} {len(valid):>4}"
              + auc_str + " |" + auc_rot_str
              + f" {throughput:>7.2f} {gpu_gb:>8.3f}")

    print("=" * len(header))
    print(f"\nDetailed results: {results_path}")


if __name__ == "__main__":
    main()
