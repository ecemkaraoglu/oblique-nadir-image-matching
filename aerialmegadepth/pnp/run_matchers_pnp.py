import argparse
import csv
import os
import time
import traceback
from pathlib import Path

import cv2
import h5py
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


def quat_to_rotmat(qw, qx, qy, qz):
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx**2+qz**2),   2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),     2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
    ])


def parse_images_txt(images_file):
    poses = {}
    content_idx = 0
    with open(images_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            content_idx += 1
            if content_idx % 2 == 1:
                p = line.split()
                R = quat_to_rotmat(float(p[1]), float(p[2]), float(p[3]), float(p[4]))
                t = np.array([float(p[5]), float(p[6]), float(p[7])])
                poses[" ".join(p[9:])] = {"R": R, "t": t, "camera_id": int(p[8])}
    return poses


def parse_cameras_txt(cameras_file):
    cameras = {}
    with open(cameras_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            cameras[int(p[0])] = {"model": p[1], "width": int(p[2]),
                                  "height": int(p[3]),
                                  "params": [float(x) for x in p[4:]]}
    return cameras


def intrinsics(camera):
    p = camera["params"]
    if camera["model"] == "SIMPLE_PINHOLE":
        return p[0], p[0], p[1], p[2]
    if camera["model"] == "PINHOLE":
        return p[0], p[1], p[2], p[3]
    raise ValueError(f"Unsupported camera model for PnP: {camera['model']}")


def build_K(camera, resize):
    fx, fy, cx, cy = intrinsics(camera)
    sx = resize / camera["width"]
    sy = resize / camera["height"]
    return np.array([[fx * sx, 0, cx * sx],
                     [0, fy * sy, cy * sy],
                     [0, 0, 1]], dtype=np.float64)


def angle_error_mat(R1, R2):
    cos = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1., 1.)
    return float(np.rad2deg(np.abs(np.arccos(cos))))


def angle_error_vec(v1, v2):
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def gt_relative_pose(p0, p1):
    R_rel = p1["R"] @ p0["R"].T
    t_rel = p1["t"] - R_rel @ p0["t"]
    n = np.linalg.norm(t_rel)
    return (R_rel, t_rel / n) if n > 1e-8 else (None, None)


def estimate_pose_poselib(kpts0, kpts1, K0, K1):
    try:
        import poselib
        if len(kpts0) < 5:
            return None, None, 0
        cam0 = {"model": "PINHOLE", "width": 1, "height": 1,
                "params": [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]]}
        cam1 = {"model": "PINHOLE", "width": 1, "height": 1,
                "params": [K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]]}
        M, info = poselib.estimate_relative_pose(
            kpts0.astype(np.float64), kpts1.astype(np.float64), cam0, cam1,
            {"max_epipolar_error": 1.0, "success_prob": 0.9999,
             "min_iterations": 50, "max_iterations": 10000})
        n_inliers = int(np.sum(info["inliers"]))
        if n_inliers < 5:
            return None, None, n_inliers
        return np.array(M.R), np.array(M.t).flatten(), n_inliers
    except Exception:
        traceback.print_exc()
        return None, None, 0


def lift_nadir_keypoints(kpts1_resized, cam1, pose1, depth, resize):
    sx = resize / cam1["width"]
    sy = resize / cam1["height"]
    u = kpts1_resized[:, 0] / sx
    v = kpts1_resized[:, 1] / sy
    h, w = depth.shape
    j = np.floor(u).astype(int)
    i = np.floor(v).astype(int)
    inside = (j >= 0) & (j < w) & (i >= 0) & (i < h)
    D = np.zeros(len(u))
    D[inside] = depth[i[inside], j[inside]]
    valid = D > 0
    fx, fy, cx, cy = intrinsics(cam1)
    xc = np.stack([(u[valid] - cx) * D[valid] / fx,
                   (v[valid] - cy) * D[valid] / fy,
                   D[valid]], axis=1)
    Xw = (pose1["R"].T @ (xc - pose1["t"]).T).T
    return Xw, valid


def estimate_pose_pnp(Xw, xy, K, args):
    if len(Xw) < args.min_pnp_points:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        Xw.astype(np.float64), xy.astype(np.float64), K, None,
        iterationsCount=args.pnp_iterations,
        reprojectionError=args.pnp_thresh_px,
        confidence=args.pnp_confidence,
        flags=getattr(cv2, "SOLVEPNP_" + args.pnp_solver))
    if not ok or inliers is None or len(inliers) < args.min_pnp_points:
        return None
    inl = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(Xw[inl], xy[inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(Xw[inl], rvec, tvec, K, None)
    reproj = np.linalg.norm(proj.reshape(-1, 2) - xy[inl], axis=1)
    return {"R": R, "t": tvec.ravel(), "rvec": rvec.ravel(),
            "n_inliers": int(len(inl)), "median_reproj_px": float(np.median(reproj))}


FAIL = -1.0


def process_pair(matcher, img0_path, img1_path, gt, depth1, args):
    out = {"num_matches": -1, "time_sec": -1.0,
           "rot_err": FAIL, "trans_err": FAIL, "pose_err": FAIL, "e_inliers": 0,
           "pnp_n_lifted": 0, "pnp_n_inliers": 0, "pnp_median_reproj_px": FAIL,
           "e_center": FAIL, "e_center_h": FAIL, "e_center_v": FAIL,
           "e_center_rel": FAIL, "e_rot_abs": FAIL}
    try:
        img0 = matcher.load_image(str(img0_path), resize=args.resize)
        img1 = matcher.load_image(str(img1_path), resize=args.resize)
        if args.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = matcher(img0, img1)
        if args.device == "cuda":
            torch.cuda.synchronize()
        out["time_sec"] = time.perf_counter() - t0

        kpts0, kpts1 = result["matched_kpts0"], result["matched_kpts1"]
        if isinstance(kpts0, torch.Tensor):
            kpts0 = kpts0.cpu().numpy()
        if isinstance(kpts1, torch.Tensor):
            kpts1 = kpts1.cpu().numpy()
        kpts0 = np.asarray(kpts0, dtype=np.float64).reshape(-1, 2)
        kpts1 = np.asarray(kpts1, dtype=np.float64).reshape(-1, 2)
        out["num_matches"] = len(kpts0)
        if len(kpts0) == 0:
            return out

        if gt["R_rel"] is not None:
            R_est, t_est, n_inl = estimate_pose_poselib(kpts0, kpts1, gt["K0"], gt["K1"])
            out["e_inliers"] = n_inl
            if R_est is not None:
                eR = angle_error_mat(gt["R_rel"], R_est)
                et = angle_error_vec(gt["t_rel"], t_est)
                et = min(et, 180.0 - et)
                out.update({"rot_err": eR, "trans_err": et, "pose_err": max(eR, et)})

        if depth1 is not None:
            Xw, valid = lift_nadir_keypoints(kpts1, gt["cam1"], gt["pose1"], depth1, args.resize)
            out["pnp_n_lifted"] = int(valid.sum())
            res = estimate_pose_pnp(Xw, kpts0[valid], gt["K0"], args)
            if res is not None:
                C_est = -res["R"].T @ res["t"]
                d = C_est - gt["C0"]
                e_center = float(np.linalg.norm(d))
                out.update({
                    "pnp_n_inliers": res["n_inliers"],
                    "pnp_median_reproj_px": res["median_reproj_px"],
                    "e_center": e_center,
                    "e_center_rel": e_center / gt["baseline"] if gt["baseline"] > 0 else FAIL,
                    "e_rot_abs": angle_error_mat(gt["pose0"]["R"], res["R"]),
                    "rvec_x": res["rvec"][0], "rvec_y": res["rvec"][1], "rvec_z": res["rvec"][2],
                    "tvec_x": res["t"][0], "tvec_y": res["t"][1], "tvec_z": res["t"][2],
                    "C_est_x": C_est[0], "C_est_y": C_est[1], "C_est_z": C_est[2],
                })
                if args.up_vec is not None:
                    up = args.up_vec
                    out["e_center_v"] = float(abs(up @ d))
                    out["e_center_h"] = float(np.linalg.norm(d - (up @ d) * up))
        return out
    except Exception:
        traceback.print_exc()
        return out


E_THRESHOLDS = [1, 2, 3, 5, 10, 15]
POS_THRESHOLDS = [1, 2, 5, 10]

PAIR_COLS = ["tilt_oblique", "tilt_nadir", "view_angle", "relative_angle",
             "parallax_angle", "covis_score", "shared_pts", "distance"]
RESULT_COLS = ["num_matches", "time_sec", "gpu_mem_gb",
               "rot_err", "trans_err", "pose_err", "e_inliers",
               "pnp_n_lifted", "pnp_n_inliers", "pnp_median_reproj_px",
               "e_center", "e_center_h", "e_center_v", "e_center_rel",
               "e_rot_abs",
               "rvec_x", "rvec_y", "rvec_z", "tvec_x", "tvec_y", "tvec_z",
               "C_est_x", "C_est_y", "C_est_z",
               "C_gt_x", "C_gt_y", "C_gt_z", "baseline"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs_csv", required=True)
    ap.add_argument("--scene_dir", required=True,
                    help=".../localized_dense_metric (images/, sparse-txt/, depths/ inside)")
    ap.add_argument("--output_dir", default=".")
    ap.add_argument("--output_csv", default="results_pnp.csv")
    ap.add_argument("--scene", default="")
    ap.add_argument("--resize", type=int, default=512)
    ap.add_argument("--matchers", nargs="+", required=True)
    ap.add_argument("--max_pairs", type=int, default=100000,
                    help="Default loads every pair; set small for test runs.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--up", default=None,
                    help="Scene up vector 'x,y,z' (optional). Pass as \"--up=x,y,z\".")
    ap.add_argument("--pnp_thresh_px", type=float, default=2.0,
                    help="RANSAC reprojection threshold in resize-space pixels.")
    ap.add_argument("--pnp_iterations", type=int, default=10000)
    ap.add_argument("--pnp_confidence", type=float, default=0.9999)
    ap.add_argument("--pnp_solver", default="P3P",
                    choices=["P3P", "AP3P", "SQPNP", "EPNP", "ITERATIVE"])
    ap.add_argument("--min_pnp_points", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.up_vec = None
    if args.up:
        u = np.array([float(v) for v in args.up.split(",")])
        args.up_vec = u / np.linalg.norm(u)

    cv2.setRNGSeed(args.seed)
    torch.set_float32_matmul_precision("highest")

    scene_dir = Path(args.scene_dir)
    images_dir = scene_dir / "images"
    sparse_dir = scene_dir / "sparse-txt"
    depth_dir = scene_dir / "depths"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device     : {args.device}")
    print(f"Scene dir  : {scene_dir}")
    print(f"Matchers   : {args.matchers}")
    print(f"Resize     : {args.resize}")
    print(f"PnP        : {args.pnp_solver} + RANSAC {args.pnp_thresh_px} px (resize space) + LM refine")
    print(f"Up vector  : {args.up_vec if args.up_vec is not None else 'not given'}\n")

    print("Loading ground truth ...")
    poses = parse_images_txt(sparse_dir / "images.txt")
    cams = parse_cameras_txt(sparse_dir / "cameras.txt")
    print(f"  {len(poses)} poses, {len(cams)} cameras\n")

    pairs, total = [], 0
    with open(args.pairs_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            if len(pairs) < args.max_pairs:
                pairs.append(row)
    print(f"Loaded {len(pairs)} pairs")
    if total > len(pairs):
        print(f"WARNING: {args.pairs_csv} holds {total} pairs but only {len(pairs)} "
              f"were loaded (--max_pairs={args.max_pairs}).")
    print()

    gt_data, depth_cache = [], {}
    for pair in pairs:
        n0, n1 = pair["img_oblique"], pair["img_nadir"]
        if n0 not in poses or n1 not in poses:
            gt_data.append(None)
            continue
        p0, p1 = poses[n0], poses[n1]
        c0, c1 = cams[p0["camera_id"]], cams[p1["camera_id"]]
        R_rel, t_rel = gt_relative_pose(p0, p1)
        C0 = -p0["R"].T @ p0["t"]
        C1 = -p1["R"].T @ p1["t"]
        if n1 not in depth_cache:
            dp = depth_dir / (os.path.splitext(n1)[0] + ".h5")
            if dp.is_file():
                with h5py.File(dp, "r") as h:
                    depth_cache[n1] = np.asarray(h["depth"], dtype=np.float64)
            else:
                print(f"WARNING: no depth map for {n1}")
                depth_cache[n1] = None
        gt_data.append({"pose0": p0, "pose1": p1, "cam1": c1,
                        "K0": build_K(c0, args.resize), "K1": build_K(c1, args.resize),
                        "R_rel": R_rel, "t_rel": t_rel,
                        "C0": C0, "baseline": float(np.linalg.norm(C0 - C1))})

    results_path = output_dir / args.output_csv
    fieldnames = ["matcher", "pair_idx", "img_oblique", "img_nadir"] + PAIR_COLS + RESULT_COLS
    results_file = open(results_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(results_file, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    from vismatch import get_matcher
    from vismatch.utils import disable_xformers
    summary = {}

    for name in args.matchers:
        print("=" * 72 + f"\n  Matcher: {name}\n" + "=" * 72)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print("  Loading model ...", end=" ", flush=True)
        try:
            extra = {"steerer_type": "equi_B"} if name == "affine-steerers" else {}
            matcher = get_matcher(name, device=args.device, **extra)
            if args.device == "cuda":
                disable_xformers()
            print("done")
        except Exception:
            print("FAILED, skipping.")
            traceback.print_exc()
            continue

        rows, times = [], []
        for idx, (pair, gt) in enumerate(zip(pairs, gt_data)):
            p0 = images_dir / pair["img_oblique"]
            p1 = images_dir / pair["img_nadir"]
            if gt is None or not p0.exists() or not p1.exists():
                print(f"  [{idx+1:3d}/{len(pairs)}] SKIP")
                continue
            m = process_pair(matcher, p0, p1, gt, depth_cache[pair["img_nadir"]], args)
            gpu = torch.cuda.max_memory_allocated() / 1024**3 if args.device == "cuda" else 0.0
            row = {"matcher": name, "pair_idx": idx,
                   "img_oblique": pair["img_oblique"], "img_nadir": pair["img_nadir"],
                   **{c: pair.get(c, "") for c in PAIR_COLS},
                   **m, "gpu_mem_gb": round(gpu, 4), "baseline": gt["baseline"],
                   "C_gt_x": gt["C0"][0], "C_gt_y": gt["C0"][1], "C_gt_z": gt["C0"][2]}
            writer.writerow(row)
            results_file.flush()
            rows.append(m)
            if m["time_sec"] > 0:
                times.append(m["time_sec"])
            e_str = f"pose={m['pose_err']:6.2f}" if m["pose_err"] >= 0 else "pose=FAIL"
            p_str = (f"e_center={m['e_center']:8.3f}  e_rot_abs={m['e_rot_abs']:6.3f}"
                     if m["e_center"] >= 0 else "pnp=FAIL")
            print(f"  [{idx+1:3d}/{len(pairs)}] m={m['num_matches']:5d}  "
                  f"lift={m['pnp_n_lifted']:5d}  inl={m['pnp_n_inliers']:5d}  "
                  f"t={m['time_sec']:.2f}s  {e_str}  {p_str}")

        gpu = torch.cuda.max_memory_allocated() / 1024**3 if args.device == "cuda" else 0.0
        summary[name] = {"rows": rows, "times": times, "gpu": gpu}
        del matcher
        if args.device == "cuda":
            torch.cuda.empty_cache()

    results_file.close()

    label = f" - Scene {args.scene}" if args.scene else ""
    print("\n" + "=" * 100)
    print(f"  SUMMARY - AerialMegaDepth{label}")
    print(f"  Relative pose AUC (deg, thresholds {E_THRESHOLDS}) | "
          f"PnP position AUC (units, thresholds {POS_THRESHOLDS}, provisional)")
    print("=" * 100)
    for name, info in summary.items():
        rows = [r for r in info["rows"] if r["num_matches"] >= 0]
        if not rows:
            print(f"  {name:<24} N/A")
            continue
        auc_e = pose_auc([r["pose_err"] for r in rows], E_THRESHOLDS)
        auc_p = pose_auc([r["e_center"] for r in rows], POS_THRESHOLDS)
        ok = [r for r in rows if r["e_center"] >= 0]
        med_pos = np.median([r["e_center"] for r in ok]) if ok else float("nan")
        med_R = np.median([r["e_rot_abs"] for r in ok]) if ok else float("nan")
        thr = 1.0 / np.mean(info["times"]) if info["times"] else -1.0
        print(f"  {name:<24} n={len(rows):3d}  E-AUC: "
              + " ".join(f"{a:.3f}" for a in auc_e)
              + "  |  PnP-AUC: " + " ".join(f"{a:.3f}" for a in auc_p)
              + f"  |  PnP ok {len(ok)}/{len(rows)}  med e_center {med_pos:.3f}  "
                f"med e_rot_abs {med_R:.3f}  |  {thr:.2f} pair/s  {info['gpu']:.3f} GB")
    print("=" * 100)
    print(f"\nDetailed results: {results_path}")


if __name__ == "__main__":
    main()
