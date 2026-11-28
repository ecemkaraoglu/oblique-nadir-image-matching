import argparse
import csv
import glob
import os
from pathlib import Path

import cv2
import numpy as np

THRESHOLDS = [0.5, 1, 2, 3, 5, 10, 15, 30]
_trapz = getattr(np, "trapezoid", None) or np.trapz


def quat_to_rotmat(qw, qx, qy, qz):
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx**2+qz**2),   2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),     2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
    ])


def parse_images_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if not l.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    poses = {}
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        R = quat_to_rotmat(*[float(x) for x in p[1:5]])
        t = np.array([float(x) for x in p[5:8]])
        poses[" ".join(p[9:])] = {"R": R, "t": t, "camera_id": int(p[8])}
    return poses


def parse_cameras_txt(path):
    cams = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]),
                               "params": [float(x) for x in p[4:]]}
    return cams


def K_of(cam):
    p = cam["params"]
    if cam["model"] == "SIMPLE_PINHOLE":
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif cam["model"] == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    else:
        raise ValueError(f"Unsupported camera model: {cam['model']}")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def plane_height(points3d_path, n):
    vals = []
    with open(points3d_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            vals.append(n @ np.array([float(p[1]), float(p[2]), float(p[3])]))
    vals = np.array(vals)
    return float(np.median(vals)), np.percentile(vals, [5, 25, 50, 75, 95]), len(vals)


def rays(R, K, uv):
    x = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    d = x @ R
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def intersect(C, d, n, h):
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (h - n @ C) / denom
    G = C[None, :] + lam[:, None] * d
    return G, lam


def pair_errors(R_gt, t_gt, R_est, t_est, K, W, H, nadir, n, h, grid, min_below):
    sin_min = np.sin(np.deg2rad(min_below))
    cx, cy = K[0, 2], K[1, 2]
    us = (np.arange(grid) + 0.5) * W / grid
    vs = (np.arange(grid) + 0.5) * H / grid
    uv = np.r_[[[cx, cy]], np.array([(u, v) for v in vs for u in us])]

    C_gt = -R_gt.T @ t_gt
    d_gt = rays(R_gt, K, uv)
    G_gt, lam_gt = intersect(C_gt, d_gt, n, h)
    valid = (lam_gt > 0) & (-(d_gt @ n) >= sin_min)

    Rn, tn, Kn, Wn, Hn = nadir
    xc = G_gt @ Rn.T + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        px = xc @ Kn.T
        u_n, v_n = px[:, 0] / px[:, 2], px[:, 1] / px[:, 2]
    in_nadir = (xc[:, 2] > 0) & (u_n >= 0) & (u_n < Wn) & (v_n >= 0) & (v_n < Hn)

    if R_est is None:
        e = np.full(len(uv), np.inf)
    else:
        C_est = -R_est.T @ t_est
        d_est = rays(R_est, K, uv)
        G_est, lam_est = intersect(C_est, d_est, n, h)
        e = np.linalg.norm(G_est - G_gt, axis=1)
        e[~(lam_est > 0)] = np.inf

    def med(mask):
        return float(np.median(e[mask])) if mask.any() else np.nan

    mA = np.zeros(len(uv), bool); mA[0] = valid[0]
    mB = valid.copy(); mB[0] = False
    mC = mB & in_nadir
    return {"e_ground_A": med(mA), "e_ground_B": med(mB), "e_ground_C": med(mC),
            "n_valid_B": int(mB.sum()), "n_valid_C": int(mC.sum())}


def pose_auc(errors, thresholds):
    errors = np.sort(np.asarray(errors, float))
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    aucs = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        aucs.append(_trapz(r, x=e) / t)
    return aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="folder with results_pnp_<scene>_<set>_*.csv")
    ap.add_argument("--scene_dir", required=True, help=".../localized_dense_metric")
    ap.add_argument("--scene", default="0001")
    ap.add_argument("--set", required=True, help="tag in the file names, e.g. p20 or hard")
    ap.add_argument("--up", required=True, help='scene up vector, e.g. "--up=-0.014,-0.005,1.0"')
    ap.add_argument("--plane_h", type=float, default=None, help="plane offset h; default: median of n^T X over points3D")
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--min_below_deg", type=float, default=10.0)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    n = np.array([float(x) for x in args.up.split(",")]); n /= np.linalg.norm(n)
    sparse = Path(args.scene_dir) / "sparse-txt"
    poses = parse_images_txt(sparse / "images.txt")
    cams = parse_cameras_txt(sparse / "cameras.txt")

    if args.plane_h is None:
        h, pct, npts = plane_height(sparse / "points3D.txt", n)
        print(f"Plane h = {h:.2f} m (median of n^T X over {npts} points; "
              f"5/25/50/75/95 %: {', '.join(f'{x:.1f}' for x in pct)})")
    else:
        h = args.plane_h
        print(f"Plane h = {h:.2f} m (given)")

    pattern = os.path.join(args.results_dir, f"*results_pnp_{args.scene}_{args.set}_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No files match {pattern}")
    os.makedirs(args.output_dir, exist_ok=True)

    out_rows, summary = [], []
    for f in files:
        tag = os.path.basename(f).split(f"results_pnp_{args.scene}_{args.set}_")[1][:-4]
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        for m in sorted({r["matcher"] for r in rows}):
            name = tag if m == "romav2" else m
            per = {"A": [], "B": [], "C": []}
            for r in [r for r in rows if r["matcher"] == m]:
                gq = poses[r["img_oblique"]]; gn = poses[r["img_nadir"]]
                cq = cams[gq["camera_id"]]; cn = cams[gn["camera_id"]]
                K = K_of(cq)
                if r.get("rvec_x", "") not in ("", None):
                    rvec = np.array([float(r[k]) for k in ("rvec_x", "rvec_y", "rvec_z")])
                    t_est = np.array([float(r[k]) for k in ("tvec_x", "tvec_y", "tvec_z")])
                    R_est = cv2.Rodrigues(rvec)[0]
                else:
                    R_est, t_est = None, None
                res = pair_errors(gq["R"], gq["t"], R_est, t_est, K, cq["width"], cq["height"],
                                  (gn["R"], gn["t"], K_of(cn), cn["width"], cn["height"]),
                                  n, h, args.grid, args.min_below_deg)
                for s in "ABC":
                    per[s].append(res[f"e_ground_{s}"])
                out_rows.append({"matcher": name, "pair_idx": r["pair_idx"],
                                 "img_oblique": r["img_oblique"], "img_nadir": r["img_nadir"],
                                 "tilt_oblique": r.get("tilt_oblique", ""),
                                 "pnp_solved": int(R_est is not None),
                                 **{k: ("" if isinstance(v, float) and np.isnan(v) else
                                        (-1.0 if isinstance(v, float) and np.isinf(v) else v))
                                    for k, v in res.items()}})
            line = {"matcher": name, "n_pairs": len(per["A"])}
            for s in "ABC":
                e = np.array(per[s]); used = e[~np.isnan(e)]
                line[f"n_used_{s}"] = len(used)
                for t, a in zip(THRESHOLDS, pose_auc(used, THRESHOLDS) if len(used) else [np.nan]*len(THRESHOLDS)):
                    line[f"AUC_{s}@{t}m"] = round(float(a), 4)
            summary.append(line)
            print(f"{name:26s} AUC@1m  A {line['AUC_A@1m']:.3f}  B {line['AUC_B@1m']:.3f}  "
                  f"C {line['AUC_C@1m']:.3f}   (pairs used A/B/C: "
                  f"{line['n_used_A']}/{line['n_used_B']}/{line['n_used_C']} of {line['n_pairs']})")

    base = f"ground_error_{args.scene}_{args.set}"
    with open(os.path.join(args.output_dir, base + "_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
    with open(os.path.join(args.output_dir, base + "_auc.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    print(f"\nSaved: {base}_pairs.csv, {base}_auc.csv  ->  {args.output_dir}")
    print("Pair values: -1 = infinite error (PnP failed or ray misses the plane); empty = no valid pixel in that set.")


if __name__ == "__main__":
    main()
