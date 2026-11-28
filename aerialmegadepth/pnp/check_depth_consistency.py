import argparse
import csv
import os
import sys
from collections import defaultdict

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
            parts = line.split()
            cams[int(parts[0])] = {
                "model": parts[1],
                "width": int(parts[2]),
                "height": int(parts[3]),
                "params": np.array([float(p) for p in parts[4:]]),
            }
    return cams


def read_all_image_names(path):
    names = set()
    with open(path, "r", encoding="utf-8") as f:
        is_pose_line = True
        for line in f:
            if line.startswith("#"):
                continue
            if is_pose_line:
                parts = line.split()
                if parts:
                    names.add(parts[9])
            is_pose_line = not is_pose_line
    return names


def read_images_subset(path, wanted_names):
    images = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = (l for l in f if not l.startswith("#"))
        for pose_line in lines:
            points_line = next(lines)
            parts = pose_line.split()
            if not parts:
                continue
            name = parts[9]
            if name not in wanted_names:
                continue
            q = np.array([float(v) for v in parts[1:5]])
            t = np.array([float(v) for v in parts[5:8]])
            p = points_line.split()
            ids = [int(i) for i in p[2::3]]
            images[name] = {
                "image_id": int(parts[0]),
                "R": qvec_to_rotmat(q),
                "t": t,
                "camera_id": int(parts[8]),
                "point3d_ids": [i for i in ids if i != -1],
            }
    return images


def read_points3d_subset(path, wanted_ids):
    pts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(maxsplit=4)
            pid = int(parts[0])
            if pid in wanted_ids:
                pts[pid] = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    return pts


def camera_K(cam):
    if cam["model"] == "SIMPLE_PINHOLE":
        f, cx, cy = cam["params"]
        fx = fy = f
    elif cam["model"] == "PINHOLE":
        fx, fy, cx, cy = cam["params"]
    else:
        raise ValueError(f"Unsupported camera model: {cam['model']}")
    return fx, fy, cx, cy


def image_names_from_pair_csvs(csv_paths, all_names):
    found = set()
    for path in csv_paths:
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            print(f"[warn] empty CSV: {path}")
            continue
        name_cols = []
        for col in rows[0].keys():
            values = [os.path.basename(str(r[col]).strip()) for r in rows[:20]]
            if values and all(v in all_names for v in values):
                name_cols.append(col)
        if not name_cols:
            print(f"[warn] no image-name column found in {path}")
            continue
        print(f"  {os.path.basename(path)}: {len(rows)} pairs, "
              f"image columns = {name_cols}")
        for r in rows:
            for col in name_cols:
                found.add(os.path.basename(str(r[col]).strip()))
    return found


def depth_path_for(depth_dir, image_name):
    candidates = [
        os.path.join(depth_dir, os.path.splitext(image_name)[0] + ".h5"),
        os.path.join(depth_dir, image_name + ".h5"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def lookup(depth, u, v, mode):
    h, w = depth.shape
    if mode == "floor":
        j = np.floor(u).astype(int)
        i = np.floor(v).astype(int)
    else:
        j = np.round(u).astype(int)
        i = np.round(v).astype(int)
    inside = (j >= 0) & (j < w) & (i >= 0) & (i < h)
    d = np.zeros_like(u)
    d[inside] = depth[i[inside], j[inside]]
    return d, inside


def frac_within(x, tol):
    return float(np.mean(np.abs(x - 1.0) < tol)) if x.size else float("nan")


def med(x):
    return float(np.median(x)) if x.size else float("nan")


RADIAL_BINS = [(0.0, 0.33, "center"), (0.33, 0.66, "middle"), (0.66, 1.01, "edge")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_dir", required=True,
                    help="Path to .../localized_dense_metric")
    ap.add_argument("--pairs_csv", nargs="+", required=True,
                    help="One or more pair CSVs; images are taken from them")
    ap.add_argument("--output_csv", default=None,
                    help="Per-image results CSV (optional)")
    ap.add_argument("--max_points_per_image", type=int, default=3000,
                    help="Random subsample of observed 3D points per image")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sparse_dir = os.path.join(args.scene_dir, "sparse-txt")
    depth_dir = os.path.join(args.scene_dir, "depths")
    rng = np.random.default_rng(args.seed)

    print("Reading image list ...")
    all_names = read_all_image_names(os.path.join(sparse_dir, "images.txt"))
    print(f"  {len(all_names)} images in images.txt")

    print("Reading pair CSVs ...")
    wanted = image_names_from_pair_csvs(args.pairs_csv, all_names)
    print(f"  {len(wanted)} unique images to check")
    if not wanted:
        sys.exit("No images found. Check the pair CSV paths.")

    print("Reading cameras and poses ...")
    cams = read_cameras(os.path.join(sparse_dir, "cameras.txt"))
    images = read_images_subset(os.path.join(sparse_dir, "images.txt"), wanted)

    needed_ids = set()
    for name, im in images.items():
        ids = im["point3d_ids"]
        if len(ids) > args.max_points_per_image:
            ids = list(rng.choice(ids, args.max_points_per_image, replace=False))
        im["sample_ids"] = ids
        needed_ids.update(ids)

    print(f"Reading {len(needed_ids)} 3D points ...")
    pts3d = read_points3d_subset(os.path.join(sparse_dir, "points3D.txt"), needed_ids)

    rows = []
    pooled = defaultdict(list)

    for name in sorted(images):
        im = images[name]
        cam = cams[im["camera_id"]]
        fx, fy, cx, cy = camera_K(cam)
        W, H = cam["width"], cam["height"]
        source = "google_earth" if not name.lower().endswith(".jpg.jpg") else "flickr"

        dpath = depth_path_for(depth_dir, name)
        if dpath is None:
            print(f"[warn] no depth file for {name}")
            rows.append({"image": name, "source": source, "depth_file": "MISSING"})
            continue

        with h5py.File(dpath, "r") as f:
            depth = np.asarray(f["depth"], dtype=np.float64)

        shape_ok = depth.shape == (H, W)

        X = np.array([pts3d[i] for i in im["sample_ids"] if i in pts3d])
        if X.size == 0:
            continue
        xc = (im["R"] @ X.T).T + im["t"]
        Zc = xc[:, 2]
        front = Zc > 0
        xc, Zc = xc[front], Zc[front]
        u = fx * xc[:, 0] / Zc + cx
        v = fy * xc[:, 1] / Zc + cy
        ray = np.linalg.norm(xc, axis=1)

        half_diag = 0.5 * np.hypot(W, H)
        rad = np.hypot(u - cx, v - cy) / half_diag

        row = {
            "image": name,
            "source": source,
            "depth_file": os.path.basename(dpath),
            "depth_shape_matches_camera": shape_ok,
            "depth_valid_fraction_image": float(np.mean(depth > 0)),
            "n_points_projected": int(Zc.size),
        }

        for mode in ("floor", "round"):
            d, inside = lookup(depth, u, v, mode)
            ok = inside & (d > 0)
            rho_z = d[ok] / Zc[ok]
            rho_r = d[ok] / ray[ok]
            r_ok = rad[ok]

            row[f"{mode}_n_valid"] = int(ok.sum())
            row[f"{mode}_valid_fraction"] = float(ok.mean()) if ok.size else float("nan")
            row[f"{mode}_median_rho_z"] = med(rho_z)
            row[f"{mode}_median_rho_r"] = med(rho_r)
            row[f"{mode}_frac_rho_z_within_1pct"] = frac_within(rho_z, 0.01)
            row[f"{mode}_frac_rho_r_within_1pct"] = frac_within(rho_r, 0.01)
            row[f"{mode}_frac_rho_z_within_5pct"] = frac_within(rho_z, 0.05)
            row[f"{mode}_frac_rho_r_within_5pct"] = frac_within(rho_r, 0.05)

            for lo, hi, tag in RADIAL_BINS:
                m = (r_ok >= lo) & (r_ok < hi)
                row[f"{mode}_{tag}_median_rho_z"] = med(rho_z[m])
                row[f"{mode}_{tag}_median_rho_r"] = med(rho_r[m])
                pooled[(mode, source, tag, "z")].append(rho_z[m])
                pooled[(mode, source, tag, "r")].append(rho_r[m])
            pooled[(mode, source, "all", "z")].append(rho_z)
            pooled[(mode, source, "all", "r")].append(rho_r)

        rows.append(row)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    n_missing = sum(1 for r in rows if r.get("depth_file") == "MISSING")
    n_shape_bad = sum(1 for r in rows if r.get("depth_shape_matches_camera") is False)
    print(f"Images checked          : {len(rows)}")
    print(f"Missing depth files     : {n_missing}")
    print(f"Depth/camera size mismatch: {n_shape_bad}")

    sources = sorted({k[1] for k in pooled})
    for mode in ("floor", "round"):
        print(f"\n--- pixel lookup: {mode} ---")
        for src in sources:
            print(f"  source = {src}")
            print(f"    {'region':<8} {'n':>8} {'med rho_z':>10} {'med rho_r':>10} "
                  f"{'z<1%':>7} {'r<1%':>7} {'z<5%':>7} {'r<5%':>7}")
            for tag in ("all", "center", "middle", "edge"):
                z = pooled.get((mode, src, tag, "z"), [])
                r = pooled.get((mode, src, tag, "r"), [])
                z = np.concatenate(z) if z else np.array([])
                r = np.concatenate(r) if r else np.array([])
                print(f"    {tag:<8} {z.size:>8} {med(z):>10.4f} {med(r):>10.4f} "
                      f"{frac_within(z, .01):>7.3f} {frac_within(r, .01):>7.3f} "
                      f"{frac_within(z, .05):>7.3f} {frac_within(r, .05):>7.3f}")

    print("\nHow to read this:")
    print("  rho_z ~ 1 in every region         -> depth is z-depth (same unit as sparse model)")
    print("  rho_r ~ 1 in every region         -> depth is ray distance")
    print("  both differ from 1 by a constant  -> unit / scale mismatch")
    print("  z<1% etc. = fraction of points with |rho - 1| below that tolerance")

    if args.output_csv:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-image results written to {args.output_csv}")


if __name__ == "__main__":
    main()
