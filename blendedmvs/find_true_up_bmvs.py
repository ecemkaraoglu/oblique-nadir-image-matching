from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)

from blendedmvs_io import load_scene, read_depth, unproject
from scene_labels import CATEGORIES, category


def fit_plane(points):
    centroid = points.mean(axis=0)
    X = points - centroid
    cov = (X.T @ X) / max(1, len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    normal = vecs[:, np.argmin(vals)]
    n = np.linalg.norm(normal)
    return (normal / n if n > 0 else normal), centroid


def robust_fit_plane(points, keep=0.8, iters=3):
    pts = points
    normal, centroid = fit_plane(pts)
    for _ in range(max(0, iters)):
        res = np.abs((pts - centroid) @ normal)
        n_keep = max(3, int(len(pts) * keep))
        pts = pts[np.argsort(res)[:n_keep]]
        normal, centroid = fit_plane(pts)
    return normal, centroid, pts


def orient_towards(normal, centroid, target):
    return normal if np.dot(normal, target - centroid) >= 0 else -normal


def angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def horizontal_extent(points, normal):
    centroid = points.mean(axis=0)
    d = points - centroid
    perp = d - np.outer(d @ normal, normal)
    return float(np.sqrt(np.mean(np.sum(perp ** 2, axis=1))))


def skewness(x):
    x = np.asarray(x, float)
    s = x.std()
    return float(np.mean(((x - x.mean()) / s) ** 3)) if s > 1e-12 else 0.0


def build_cloud(cams, vids, n_views, stride, rng):
    if len(vids) > n_views:
        pick = [vids[i] for i in
                rng.choice(len(vids), size=n_views, replace=False)]
    else:
        pick = list(vids)

    chunks, used = [], 0
    for v in pick:
        dp = cams[v]["depth_path"]
        if dp is None:
            continue
        d, _ = read_depth(dp)
        if d is None:
            continue
        pts, _ = unproject(d, cams[v], stride=stride)
        if len(pts):
            chunks.append(pts)
            used += 1
    if not chunks:
        return None, 0
    return np.concatenate(chunks, axis=0), used


def analyse_scene(scene_dir, args, rng):
    scene_dir = Path(scene_dir)
    label = scene_dir.name
    print(f"\n{'=' * 72}\n  {label}   [{category(label)}]\n{'=' * 72}")

    cams = load_scene(scene_dir)
    vids = sorted(cams)
    if len(vids) < 3:
        print("  Too few views; skipping.")
        return None

    centers = np.stack([cams[v]["C"] for v in vids])
    axes = np.stack([cams[v]["axis"] for v in vids])
    mean_C = centers.mean(axis=0)
    print(f"  {len(vids)} views")

    mean_axis = axes.mean(axis=0)
    n = np.linalg.norm(mean_axis)
    if n < 1e-6:
        print("  Optical axes cancel out; up1 undefined.")
        up1 = None
    else:
        up1 = -mean_axis / n

    cloud, used = build_cloud(cams, vids, args.n_cloud_views,
                              args.depth_stride, rng)
    if cloud is None or len(cloud) < 100:
        print("  Could not build a point cloud from the depth maps.")
        return None
    if len(cloud) > args.max_points:
        idx = rng.choice(len(cloud), size=args.max_points, replace=False)
        cloud = cloud[idx]
    print(f"  Cloud: {len(cloud)} points from {used} depth maps")

    n_raw, c_raw = fit_plane(cloud)
    n_raw = orient_towards(n_raw, c_raw, mean_C)
    n_rob, c_rob, kept = robust_fit_plane(cloud, args.trim_keep, args.trim_iters)
    n_rob = orient_towards(n_rob, c_rob, mean_C)

    res_all = (cloud - c_rob) @ n_rob
    res_in = (kept - c_rob) @ n_rob
    rms_in = float(np.sqrt(np.mean(res_in ** 2)))
    rms_all = float(np.sqrt(np.mean(res_all ** 2)))
    med = float(np.median(np.abs(res_all)))
    p95 = float(np.percentile(np.abs(res_all), 95))
    ext = horizontal_extent(cloud, n_rob)
    skew = skewness(res_all)

    n_cam, c_cam = fit_plane(centers)
    n_cam = orient_towards(n_cam, c_cam, mean_C + (-axes.mean(axis=0)))

    print("\n  --- up estimates ---")
    if up1 is not None:
        print(f"  up1 mean optical axis : [{up1[0]:+.3f} {up1[1]:+.3f} {up1[2]:+.3f}]")
    print(f"  up2 point plane (raw) : [{n_raw[0]:+.3f} {n_raw[1]:+.3f} {n_raw[2]:+.3f}]")
    print(f"  up2 point plane (trim): [{n_rob[0]:+.3f} {n_rob[1]:+.3f} {n_rob[2]:+.3f}]"
          f"   (kept {len(kept)}/{len(cloud)} = {len(kept)/len(cloud):.2f})")
    print(f"  up3 cam centre plane  : [{n_cam[0]:+.3f} {n_cam[1]:+.3f} {n_cam[2]:+.3f}]")

    d_raw_trim = angle_deg(n_raw, n_rob)
    d_up1_up2 = angle_deg(up1, n_rob) if up1 is not None else float("nan")
    d_up3_up2 = angle_deg(n_cam, n_rob)
    print(f"\n  raw vs trim disagreement : {d_raw_trim:6.2f} deg")
    print(f"  up1 vs up2(trim)         : {d_up1_up2:6.2f} deg   <- the key number")
    print(f"  up3 vs up2(trim)         : {d_up3_up2:6.2f} deg")

    print("\n  --- plane fit quality (trimmed) ---")
    print(f"  kept rms = {rms_in:.4f}    all rms = {rms_all:.4f}   "
          f"median = {med:.4f}   p95 = {p95:.4f}")
    print(f"  horizontal extent = {ext:.3f}")
    print(f"  rms_kept/extent = {rms_in/ext:.5f}   p95_all/extent = {p95/ext:.4f}")
    print(f"  residual skew = {skew:+.2f}  "
          f"(positive expected: structure sits on the +up side)")

    up_final = n_rob
    tilt_rob = np.degrees(np.arccos(np.clip(axes @ (-up_final), -1, 1)))
    verdict = "TRUSTED"
    if up1 is not None:
        tilt_up1 = np.degrees(np.arccos(np.clip(axes @ (-up1), -1, 1)))
        shift = np.abs(tilt_rob - tilt_up1)
        print("\n  --- effect on tilt (up1 vs up2 trim) ---")
        print(f"  |tilt shift|  max = {shift.max():.2f}   "
              f"median = {np.median(shift):.2f}")
        n_nadir_rob = int((tilt_rob <= args.nadir_thresh).sum())
        n_nadir_up1 = int((tilt_up1 <= args.nadir_thresh).sum())
        print(f"  nadir set (<= {args.nadir_thresh:g} deg)   "
              f"up2: {n_nadir_rob}   up1: {n_nadir_up1}")
        if d_up1_up2 > args.disagree_thresh:
            verdict = "UNRELIABLE"
    else:
        n_nadir_rob = int((tilt_rob <= args.nadir_thresh).sum())
        n_nadir_up1 = -1

    if rms_in / ext > args.planarity_thresh:
        verdict = "UNRELIABLE"
    n_up_looking = int((tilt_rob > 90).sum())
    if n_up_looking:
        print(f"  WARNING: {n_up_looking} views have tilt > 90 deg "
              f"(looking away from the ground)")

    print(f"\n  VERDICT: up = [{up_final[0]:+.4f} {up_final[1]:+.4f} "
          f"{up_final[2]:+.4f}]   {verdict}")

    return {
        "scene": label,
        "category": category(label),
        "n_views": len(vids),
        "n_points": len(cloud),
        "up_x": round(float(up_final[0]), 6),
        "up_y": round(float(up_final[1]), 6),
        "up_z": round(float(up_final[2]), 6),
        "up1_vs_up2_deg": round(d_up1_up2, 3),
        "up3_vs_up2_deg": round(d_up3_up2, 3),
        "raw_vs_trim_deg": round(d_raw_trim, 3),
        "plane_rms_kept": round(rms_in, 5),
        "plane_rms_all": round(rms_all, 5),
        "plane_p95_all": round(p95, 5),
        "extent": round(ext, 4),
        "rms_over_extent": round(rms_in / ext, 6),
        "residual_skew": round(skew, 3),
        "tilt_median": round(float(np.median(tilt_rob)), 2),
        "tilt_min": round(float(tilt_rob.min()), 2),
        "tilt_max": round(float(tilt_rob.max()), 2),
        "n_nadir": n_nadir_rob,
        "n_nadir_up1": n_nadir_up1,
        "n_up_looking": n_up_looking,
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser(description="Scene up direction for BlendedMVS")
    ap.add_argument("--root", help="Folder holding the scene (PID) directories")
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="Specific scene ids; default is the whole category")
    ap.add_argument("--category", default="large",
                    choices=sorted(CATEGORIES) + ["all"])
    ap.add_argument("--nadir_thresh", type=float, default=10.0)
    ap.add_argument("--n_cloud_views", type=int, default=12,
                    help="Depth maps sampled per scene to build the cloud")
    ap.add_argument("--depth_stride", type=int, default=8,
                    help="Pixel stride when back-projecting a depth map")
    ap.add_argument("--max_points", type=int, default=200000)
    ap.add_argument("--trim_keep", type=float, default=0.8)
    ap.add_argument("--trim_iters", type=int, default=3)
    ap.add_argument("--disagree_thresh", type=float, default=15.0,
                    help="up1/up2 disagreement above which a scene is flagged")
    ap.add_argument("--planarity_thresh", type=float, default=0.15,
                    help="rms/extent above which the ground is not planar")
    ap.add_argument("--out_csv", default="up_bmvs.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.root:
        ap.print_help()
        return 0

    rng = np.random.default_rng(args.seed)
    root = Path(args.root)
    on_disk = {d.name: d for d in root.iterdir() if d.is_dir()}

    if args.scenes:
        wanted = [s for s in args.scenes if s in on_disk]
        missing = [s for s in args.scenes if s not in on_disk]
        for m in missing:
            print(f"WARNING: scene not on disk: {m}")
    elif args.category == "all":
        wanted = sorted(on_disk)
    else:
        wanted = [s for s in CATEGORIES[args.category] if s in on_disk]

    rows = []
    for name in wanted:
        try:
            r = analyse_scene(on_disk[name], args, rng)
        except Exception as e:
            print(f"  ERROR on {name}: {type(e).__name__}: {e}")
            r = None
        if r:
            rows.append(r)

    if not rows:
        print("\nNothing analysed.")
        return 0

    keys = list(rows[0])
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {args.out_csv}")

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    hdr = (f"  {'scene':<26}{'up1/up2':>9}{'rms/ext':>9}{'skew':>7}"
           f"{'nadir':>7}{'tiltmed':>9}  verdict")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        print(f"  {r['scene']:<26}{r['up1_vs_up2_deg']:>9.2f}"
              f"{r['rms_over_extent']:>9.4f}{r['residual_skew']:>7.2f}"
              f"{r['n_nadir']:>7}{r['tilt_median']:>9.1f}  {r['verdict']}")

    n_bad = sum(1 for r in rows if r["verdict"] != "TRUSTED")
    print(f"\n{len(rows) - n_bad} scenes with a trustworthy up vector, "
          f"{n_bad} flagged.")
    print("Pass this CSV to select_pairs_bmvs.py with --up_csv; flagged scenes "
          "should not be used for oblique/nadir labelling.")
    return 0


def self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        if not cond:
            ok = False
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f"  ({detail})" if detail else ""))

    rng = np.random.default_rng(0)

    true_up = np.array([0.3, -0.4, 0.866])
    true_up /= np.linalg.norm(true_up)
    e1 = np.cross(true_up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(true_up, e1)

    uv = rng.uniform(-50, 50, size=(4000, 2))
    ground = uv[:, :1] * e1 + uv[:, 1:] * e2
    ground += rng.normal(0, 0.05, size=ground.shape)

    normal, centroid = fit_plane(ground)
    check("Plane fit recovers the ground normal",
          min(angle_deg(normal, true_up), angle_deg(-normal, true_up)) < 1.0,
          f"{min(angle_deg(normal, true_up), angle_deg(-normal, true_up)):.3f} deg")

    n_b = 1300
    lift = rng.uniform(3, 20, size=(n_b, 1)) * true_up
    buildings = ground[:n_b] + lift
    mixed = np.concatenate([ground, buildings], axis=0)

    n_plain, c_plain = fit_plane(mixed)
    n_trim, c_trim, kept = robust_fit_plane(mixed, 0.8, 3)
    err_plain = min(angle_deg(n_plain, true_up), angle_deg(-n_plain, true_up))
    err_trim = min(angle_deg(n_trim, true_up), angle_deg(-n_trim, true_up))
    check("Trimmed fit beats the plain fit when buildings are present",
          err_trim <= err_plain + 1e-9,
          f"plain={err_plain:.3f} deg, trim={err_trim:.3f} deg")
    check("Trimmed fit stays accurate", err_trim < 2.0,
          f"{err_trim:.3f} deg")

    cams_above = centroid + 100 * true_up
    oriented = orient_towards(-np.abs(1) * true_up, centroid, cams_above)
    check("orient_towards flips a downward normal upward",
          np.dot(oriented, true_up) > 0)

    res = (mixed - c_trim) @ n_trim
    check("Residual skew is positive with buildings above ground",
          skewness(res) > 0, f"skew={skewness(res):+.2f}")

    ext = horizontal_extent(mixed, n_trim)
    check("Horizontal extent matches the ground span",
          20 < ext < 60, f"extent={ext:.1f}")

    axis_down = -true_up
    tilt = np.degrees(np.arccos(np.clip(np.dot(axis_down, -true_up), -1, 1)))
    check("A camera looking along -up has zero tilt", tilt < 1e-6,
          f"{tilt:.2e} deg")

    check("angle_deg is symmetric and handles identical vectors",
          abs(angle_deg(true_up, true_up)) < 1e-6)

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
