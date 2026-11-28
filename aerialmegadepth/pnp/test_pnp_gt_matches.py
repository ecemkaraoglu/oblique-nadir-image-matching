import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import h5py
import numpy as np


def qvec_to_rotmat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def read_cameras(path):
    cams = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            model, params = p[1], [float(v) for v in p[4:]]
            if model == "SIMPLE_PINHOLE":
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            elif model == "PINHOLE":
                fx, fy, cx, cy = params
            else:
                raise ValueError(f"Unsupported camera model: {model}")
            cams[int(p[0])] = {
                "width": int(p[2]), "height": int(p[3]),
                "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
            }
    return cams


def read_images_subset(path, wanted_names):
    images = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = (l for l in f if not l.startswith("#"))
        for pose_line in lines:
            points_line = next(lines)
            parts = pose_line.split()
            if not parts or parts[9] not in wanted_names:
                continue
            R = qvec_to_rotmat(np.array([float(v) for v in parts[1:5]]))
            t = np.array([float(v) for v in parts[5:8]])
            vals = points_line.split()
            xs = np.array(vals[0::3], dtype=np.float64)
            ys = np.array(vals[1::3], dtype=np.float64)
            ids = np.array(vals[2::3], dtype=np.int64)
            keep = ids != -1
            images[parts[9]] = {
                "R": R, "t": t, "C": -R.T @ t,
                "camera_id": int(parts[8]),
                "xy": np.stack([xs[keep], ys[keep]], axis=1),
                "pid": ids[keep],
            }
    return images


def read_points3d_subset(path, wanted_ids):
    pts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split(maxsplit=4)
            pid = int(p[0])
            if pid in wanted_ids:
                pts[pid] = (float(p[1]), float(p[2]), float(p[3]))
    return pts


def depth_path_for(depth_dir, image_name):
    for c in (os.path.join(depth_dir, os.path.splitext(image_name)[0] + ".h5"),
              os.path.join(depth_dir, image_name + ".h5")):
        if os.path.isfile(c):
            return c
    return None


def lift_with_depth(xy, depth, K, R, t):
    h, w = depth.shape
    j = np.floor(xy[:, 0]).astype(int)
    i = np.floor(xy[:, 1]).astype(int)
    inside = (j >= 0) & (j < w) & (i >= 0) & (i < h)
    D = np.zeros(len(xy))
    D[inside] = depth[i[inside], j[inside]]
    valid = D > 0
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = np.stack([(xy[valid, 0] - cx) * D[valid] / fx,
                   (xy[valid, 1] - cy) * D[valid] / fy,
                   D[valid]], axis=1)
    Xw = (R.T @ (xc - t).T).T
    return Xw, valid


def rotation_error_deg(R_gt, R_est):
    c = (np.trace(R_gt.T @ R_est) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def solve_pnp(Xw, xy, K, args):
    if len(Xw) < args.min_points:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        Xw.astype(np.float64), xy.astype(np.float64), K, None,
        iterationsCount=args.iterations,
        reprojectionError=args.ransac_thresh_px,
        confidence=args.confidence,
        flags=getattr(cv2, "SOLVEPNP_" + args.pnp_solver),
    )
    if not ok or inliers is None or len(inliers) < args.min_points:
        return None
    inl = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(Xw[inl], xy[inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    proj, _ = cv2.projectPoints(Xw[inl], rvec, tvec, K, None)
    reproj = np.linalg.norm(proj.reshape(-1, 2) - xy[inl], axis=1)
    return {"R": R, "t": t, "n_inliers": int(len(inl)),
            "median_reproj_px": float(np.median(reproj))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_dir", required=True, help="Path to .../localized_dense_metric")
    ap.add_argument("--pairs_csv", nargs="+", required=True)
    ap.add_argument("--query_col", default="img_oblique")
    ap.add_argument("--map_col", default="img_nadir")
    ap.add_argument("--output_csv", default=None)
    ap.add_argument("--up", default=None,
                    help="Scene up vector 'x,y,z' for horizontal/vertical split (optional)")
    ap.add_argument("--ransac_thresh_px", type=float, default=4.0)
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--confidence", type=float, default=0.9999)
    ap.add_argument("--min_points", type=int, default=6)
    ap.add_argument("--pnp_solver", default="P3P",
                    choices=["P3P", "AP3P", "SQPNP", "EPNP", "ITERATIVE"],
                    help="Minimal solver inside RANSAC. EPNP and ITERATIVE failed on an "
                         "exactly planar synthetic test; P3P/AP3P did not.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cv2.setRNGSeed(args.seed)
    sparse_dir = os.path.join(args.scene_dir, "sparse-txt")
    depth_dir = os.path.join(args.scene_dir, "depths")

    up = None
    if args.up:
        up = np.array([float(v) for v in args.up.split(",")])
        up /= np.linalg.norm(up)

    pairs = []
    for path in args.pairs_csv:
        tag = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for c in (args.query_col, args.map_col):
            if rows and c not in rows[0]:
                sys.exit(f"Column '{c}' not found in {path}. Columns: {list(rows[0].keys())}")
        for r in rows:
            pairs.append((tag, os.path.basename(r[args.query_col].strip()),
                          os.path.basename(r[args.map_col].strip())))
        print(f"  {os.path.basename(path)}: {len(rows)} pairs")
    wanted = {p[1] for p in pairs} | {p[2] for p in pairs}

    print("Reading cameras and poses ...")
    cams = read_cameras(os.path.join(sparse_dir, "cameras.txt"))
    images = read_images_subset(os.path.join(sparse_dir, "images.txt"), wanted)
    missing = wanted - set(images)
    if missing:
        print(f"[warn] {len(missing)} images not in images.txt, e.g. {sorted(missing)[:3]}")

    needed_ids = set()
    for _, q, m in pairs:
        if q in images and m in images:
            needed_ids.update(np.intersect1d(images[q]["pid"], images[m]["pid"]).tolist())
    print(f"Reading {len(needed_ids)} shared 3D points ...")
    pts3d = read_points3d_subset(os.path.join(sparse_dir, "points3D.txt"), needed_ids)

    depth_cache = {}
    rows_out = []
    summary = defaultdict(list)

    print("Solving PnP ...")
    t0 = time.time()
    for tag, qname, mname in pairs:
        base = {"pair_set": tag, "img_query": qname, "img_map": mname}
        if qname not in images or mname not in images:
            for v in ("A_sparse", "B_depth"):
                rows_out.append({**base, "variant": v, "status": "image_missing"})
            continue
        q, m = images[qname], images[mname]
        Kq = cams[q["camera_id"]]["K"]
        Km = cams[m["camera_id"]]["K"]

        shared, iq, im = np.intersect1d(q["pid"], m["pid"], return_indices=True)
        xy_q = q["xy"][iq]
        xy_m = m["xy"][im]
        baseline = float(np.linalg.norm(q["C"] - m["C"]))

        XA = np.array([pts3d[p] for p in shared], dtype=np.float64).reshape(-1, 3)
        if mname not in depth_cache:
            dp = depth_path_for(depth_dir, mname)
            depth_cache[mname] = None if dp is None else \
                np.asarray(h5py.File(dp, "r")["depth"], dtype=np.float64)
        depth = depth_cache[mname]
        if depth is None:
            XB, validB = np.zeros((0, 3)), np.zeros(len(shared), dtype=bool)
        else:
            XB, validB = lift_with_depth(xy_m, depth, Km, m["R"], m["t"])

        for variant, Xw, xy in (("A_sparse", XA, xy_q), ("B_depth", XB, xy_q[validB])):
            row = {**base, "variant": variant,
                   "n_shared_points": int(len(shared)),
                   "n_pnp_input": int(len(Xw)),
                   "baseline": baseline}
            res = solve_pnp(Xw, xy, Kq, args)
            if res is None:
                row["status"] = "pnp_failed"
                rows_out.append(row)
                summary[(tag, variant, "fail")].append(1)
                continue
            C_est = -res["R"].T @ res["t"]
            d = C_est - q["C"]
            e_pos = float(np.linalg.norm(d))
            row.update({
                "status": "ok",
                "n_inliers": res["n_inliers"],
                "median_reproj_px": res["median_reproj_px"],
                "e_pos": e_pos,
                "e_pos_over_baseline": e_pos / baseline if baseline > 0 else float("nan"),
                "e_R_deg": rotation_error_deg(q["R"], res["R"]),
            })
            if up is not None:
                ev = float(abs(up @ d))
                row["e_pos_vertical"] = ev
                row["e_pos_horizontal"] = float(np.linalg.norm(d - (up @ d) * up))
            rows_out.append(row)
            for k in ("e_pos", "e_R_deg", "e_pos_over_baseline", "n_inliers",
                      "median_reproj_px", "n_pnp_input"):
                summary[(tag, variant, k)].append(row[k])
            if up is not None:
                summary[(tag, variant, "e_pos_horizontal")].append(row["e_pos_horizontal"])
                summary[(tag, variant, "e_pos_vertical")].append(row["e_pos_vertical"])
    print(f"  done in {time.time() - t0:.1f} s")

    def stats(x):
        x = np.asarray(x, dtype=float)
        return (np.median(x), np.mean(x), np.max(x)) if x.size else (np.nan,) * 3

    print("\n" + "=" * 78)
    print(f"SUMMARY  (solver {args.pnp_solver}, RANSAC {args.ransac_thresh_px} px; "
          f"e_pos in sparse-model units; e_R in degrees)")
    print("=" * 78)
    tags = sorted({p[0] for p in pairs})
    for tag in tags:
        n_pairs = sum(1 for p in pairs if p[0] == tag)
        print(f"\n[{tag}]  {n_pairs} pairs")
        for variant in ("A_sparse", "B_depth"):
            n_fail = len(summary[(tag, variant, "fail")])
            print(f"  {variant}:  solved {n_pairs - n_fail}/{n_pairs}")
            print(f"    {'quantity':<22} {'median':>10} {'mean':>10} {'max':>10}")
            keys = ["e_pos", "e_pos_over_baseline", "e_R_deg", "median_reproj_px",
                    "n_pnp_input", "n_inliers"]
            if up is not None:
                keys[1:1] = ["e_pos_horizontal", "e_pos_vertical"]
            for k in keys:
                md, mn, mx = stats(summary[(tag, variant, k)])
                print(f"    {k:<22} {md:>10.4f} {mn:>10.4f} {mx:>10.4f}")

    print("\nHow to read this:")
    print("  Both variants should give small errors (perfect matches).")
    print("  A tests PnP + error computation; B adds the depth-based lifting step.")
    print("  e_pos_over_baseline = position error relative to the query-map distance.")

    if args.output_csv:
        fields = []
        for r in rows_out:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
        print(f"\nPer-pair results written to {args.output_csv}")


if __name__ == "__main__":
    main()
