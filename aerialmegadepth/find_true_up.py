import argparse
import csv
import math
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Verify scene up direction")
    p.add_argument("--scene_paths", nargs="+", required=True)
    p.add_argument("--labels",      nargs="*", default=None)
    p.add_argument("--nadir_thresh", type=float, default=10.0)
    p.add_argument("--n_nadir_cams", type=int,   default=20)
    p.add_argument("--max_points",   type=int,   default=300000)
    p.add_argument("--trim_keep",    type=float, default=0.8)
    p.add_argument("--trim_iters",   type=int,   default=3)
    p.add_argument("--pairs_csv",    nargs="*", default=None)
    p.add_argument("--out_csv",      default=None)
    return p.parse_args()


def normalize(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v] if n > 0 else [0.0, 0.0, 0.0]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def angle_deg(a, b):
    c = max(-1.0, min(1.0, dot(normalize(a), normalize(b))))
    return math.degrees(math.acos(c))


def quaternion_to_rotation(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return [
        [1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx ** 2 + qy ** 2)],
    ]


def camera_center(R, t):
    return [-sum(R[j][i] * t[j] for j in range(3)) for i in range(3)]


def jacobi_eigen_3x3(A, iters=100):
    a = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(iters):
        off = abs(a[0][1]) + abs(a[0][2]) + abs(a[1][2])
        if off < 1e-14:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if abs(a[p][q]) < 1e-18:
                continue
            theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
            c = 1.0 / math.sqrt(t * t + 1.0)
            s = t * c
            for k in range(3):
                akp, akq = a[k][p], a[k][q]
                a[k][p] = c * akp - s * akq
                a[k][q] = s * akp + c * akq
            for k in range(3):
                apk, aqk = a[p][k], a[q][k]
                a[p][k] = c * apk - s * aqk
                a[q][k] = s * apk + c * aqk
            for k in range(3):
                vkp, vkq = V[k][p], V[k][q]
                V[k][p] = c * vkp - s * vkq
                V[k][q] = s * vkp + c * vkq
    vals = [a[i][i] for i in range(3)]
    order = sorted(range(3), key=lambda i: vals[i])
    return ([vals[i] for i in order],
            [[V[r][i] for i in order] for r in range(3)])


def fit_plane(points):
    n = len(points)
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    cz = sum(p[2] for p in points) / n
    cov = [[0.0] * 3 for _ in range(3)]
    for p in points:
        d = (p[0] - cx, p[1] - cy, p[2] - cz)
        for i in range(3):
            for j in range(3):
                cov[i][j] += d[i] * d[j]
    for i in range(3):
        for j in range(3):
            cov[i][j] /= n
    _, vecs = jacobi_eigen_3x3(cov)
    normal = normalize([vecs[0][0], vecs[1][0], vecs[2][0]])
    return normal, [cx, cy, cz]


def residuals(points, normal, centroid):
    return [ (p[0]-centroid[0])*normal[0] +
             (p[1]-centroid[1])*normal[1] +
             (p[2]-centroid[2])*normal[2] for p in points ]


def robust_fit_plane(points, keep=0.8, iters=3):
    pts = points
    normal, centroid = fit_plane(pts)
    for _ in range(max(0, iters)):
        res = residuals(pts, normal, centroid)
        ranked = sorted(range(len(pts)), key=lambda i: abs(res[i]))
        n_keep = max(3, int(len(pts) * keep))
        pts = [pts[i] for i in ranked[:n_keep]]
        normal, centroid = fit_plane(pts)
    return normal, centroid, pts


def percentile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - k) + sorted_vals[hi] * (k - lo)


def skewness(vals):
    n = len(vals)
    if n < 3:
        return float("nan")
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    if var <= 0:
        return float("nan")
    sd = math.sqrt(var)
    return sum((v - m) ** 3 for v in vals) / (n * sd ** 3)


def load_images_txt(images_txt):
    images = {}
    with open(images_txt, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    i = 0
    while i < len(lines) - 1:
        parts = lines[i].split()
        qw, qx, qy, qz = (float(parts[1]), float(parts[2]),
                          float(parts[3]), float(parts[4]))
        t = [float(parts[5]), float(parts[6]), float(parts[7])]
        name = parts[9]
        R = quaternion_to_rotation(qw, qx, qy, qz)
        images[name] = {
            "R": R,
            "C": camera_center(R, t),
            "axis": [R[2][0], R[2][1], R[2][2]],
        }
        i += 2
    return images


def load_points3d_txt(points_txt, max_points):
    total = 0
    with open(points_txt, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            total += 1
    stride = max(1, total // max_points) if max_points > 0 else 1
    pts, idx = [], 0
    with open(points_txt, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if idx % stride == 0:
                p = line.split()
                pts.append((float(p[1]), float(p[2]), float(p[3])))
            idx += 1
    return pts, total, stride


def tilt_deg(axis, up):
    c = max(-1.0, min(1.0, dot(normalize(axis), normalize(up))))
    return math.degrees(math.acos(abs(c)))


def horizontal_extent(points, up):
    ref = [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0]
    e1 = normalize([ref[0] - dot(ref, up) * up[0],
                    ref[1] - dot(ref, up) * up[1],
                    ref[2] - dot(ref, up) * up[2]])
    e2 = normalize([up[1] * e1[2] - up[2] * e1[1],
                    up[2] * e1[0] - up[0] * e1[2],
                    up[0] * e1[1] - up[1] * e1[0]])
    a = [dot(p, e1) for p in points]
    b = [dot(p, e2) for p in points]
    return max(max(a) - min(a), max(b) - min(b))


def analyse_scene(label, scene_path, args, pairs_csv=None):
    sparse = Path(scene_path) / "sparse-txt"
    print("=" * 74)
    print(f"SCENE {label}   {scene_path}")
    print("=" * 74)

    images = load_images_txt(sparse / "images.txt")
    pts, total_pts, stride = load_points3d_txt(sparse / "points3D.txt",
                                               args.max_points)
    print(f"  images: {len(images)}   3D points: {total_pts} "
          f"(sampled {len(pts)}, stride {stride})")

    Z = [0.0, 0.0, 1.0]
    mean_C = [sum(v["C"][k] for v in images.values()) / len(images)
              for k in range(3)]

    by_tilt = sorted(images.values(), key=lambda v: tilt_deg(v["axis"], Z))
    take = min(args.n_nadir_cams, len(by_tilt))
    acc = [0.0, 0.0, 0.0]
    for v in by_tilt[:take]:
        a = normalize(v["axis"])
        s = -1.0 if a[2] > 0 else 1.0
        for k in range(3):
            acc[k] += s * a[k]
    up1 = normalize([-c for c in acc])

    n_raw, c_raw = fit_plane(pts)
    if dot(n_raw, [mean_C[k] - c_raw[k] for k in range(3)]) < 0:
        n_raw = [-c for c in n_raw]
    n_rob, c_rob, kept = robust_fit_plane(pts, args.trim_keep, args.trim_iters)
    if dot(n_rob, [mean_C[k] - c_rob[k] for k in range(3)]) < 0:
        n_rob = [-c for c in n_rob]

    res_all = residuals(pts, n_rob, c_rob)
    res_in = residuals(kept, n_rob, c_rob)
    abs_all = sorted(abs(r) for r in res_all)
    rms_in = math.sqrt(sum(r * r for r in res_in) / len(res_in))
    rms_all = math.sqrt(sum(r * r for r in res_all) / len(res_all))
    med = percentile(abs_all, 0.5)
    p95 = percentile(abs_all, 0.95)
    ext = horizontal_extent(pts, n_rob)
    skew = skewness(res_all)

    centers = [v["C"] for v in images.values()]
    n_cam, c_cam = fit_plane(centers)
    if n_cam[2] < 0:
        n_cam = [-c for c in n_cam]

    print("\n  --- up estimates ---")
    print(f"  up1 nadir cam axes    : [{up1[0]:+.3f} {up1[1]:+.3f} {up1[2]:+.3f}]"
          f"  angle to Z = {angle_deg(up1, Z):6.2f} deg   (n={take})")
    print(f"  up2 point plane (raw) : [{n_raw[0]:+.3f} {n_raw[1]:+.3f} {n_raw[2]:+.3f}]"
          f"  angle to Z = {angle_deg(n_raw, Z):6.2f} deg")
    print(f"  up2 point plane (trim): [{n_rob[0]:+.3f} {n_rob[1]:+.3f} {n_rob[2]:+.3f}]"
          f"  angle to Z = {angle_deg(n_rob, Z):6.2f} deg   "
          f"(kept {len(kept)}/{len(pts)} = {len(kept)/len(pts):.2f})")
    print(f"  up3 cam centre plane  : [{n_cam[0]:+.3f} {n_cam[1]:+.3f} {n_cam[2]:+.3f}]"
          f"  angle to Z = {angle_deg(n_cam, Z):6.2f} deg")
    print(f"  raw vs trim disagreement: {angle_deg(n_raw, n_rob):.2f} deg")
    print(f"  up1 vs up2(trim)        : {angle_deg(up1, n_rob):.2f} deg")

    print("\n  --- plane fit quality (trimmed point plane) ---")
    print(f"  kept points   rms = {rms_in:.3f}        <- how planar the ground is")
    print(f"  all points    rms = {rms_all:.3f}   median = {med:.3f}   p95 = {p95:.3f}")
    print(f"  horizontal extent = {ext:.1f}")
    print(f"  rms_kept/extent = {rms_in/ext:.5f}   p95_all/extent = {p95/ext:.4f}")
    print(f"  residual skew = {skew:+.2f}   "
          f"(positive expected: structure stands on the +up side of the ground)")

    tz = {n: tilt_deg(v["axis"], Z) for n, v in images.items()}
    tu = {n: tilt_deg(v["axis"], n_rob) for n, v in images.items()}
    diffs = sorted(abs(tz[n] - tu[n]) for n in images)
    nad_z = {n for n in images if tz[n] <= args.nadir_thresh}
    nad_u = {n for n in images if tu[n] <= args.nadir_thresh}

    print("\n  --- effect on tilt (Z vs trimmed up) ---")
    print(f"  |tilt_Z - tilt_up|  max = {diffs[-1]:.2f}   "
          f"median = {percentile(diffs, 0.5):.2f}")
    print(f"  min tilt in scene   Z = {min(tz.values()):.2f}   "
          f"up = {min(tu.values()):.2f}")
    print(f"  nadir set (<= {args.nadir_thresh:g} deg)  "
          f"Z: {len(nad_z)}   up: {len(nad_u)}   "
          f"shared: {len(nad_z & nad_u)}")

    row = {
        "scene": label,
        "n_images": len(images),
        "n_points": total_pts,
        "up1_angle_to_Z": round(angle_deg(up1, Z), 3),
        "up2_raw_angle_to_Z": round(angle_deg(n_raw, Z), 3),
        "up2_trim_angle_to_Z": round(angle_deg(n_rob, Z), 3),
        "up3_angle_to_Z": round(angle_deg(n_cam, Z), 3),
        "raw_vs_trim_deg": round(angle_deg(n_raw, n_rob), 3),
        "plane_rms_kept": round(rms_in, 4),
        "plane_rms_all": round(rms_all, 4),
        "plane_p95_all": round(p95, 4),
        "extent": round(ext, 2),
        "rms_over_extent": round(rms_in / ext, 6),
        "residual_skew": round(skew, 3),
        "tilt_shift_max": round(diffs[-1], 3),
        "tilt_shift_median": round(percentile(diffs, 0.5), 3),
        "n_nadir_Z": len(nad_z),
        "n_nadir_up": len(nad_u),
        "n_nadir_shared": len(nad_z & nad_u),
    }

    if pairs_csv:
        row.update(check_pairs(pairs_csv, images, n_rob, args))

    print()
    return row


def check_pairs(pairs_csv, images, up, args):
    Z = [0.0, 0.0, 1.0]
    path = Path(pairs_csv)
    if not path.exists():
        print(f"  --- pairs CSV not found: {path}")
        return {}
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    shifts, missing = [], 0
    worst = None
    for r in rows:
        a, b = r.get("img_oblique"), r.get("img_nadir")
        if a not in images or b not in images:
            missing += 1
            continue
        dz = abs(tilt_deg(images[a]["axis"], Z) - tilt_deg(images[b]["axis"], Z))
        du = abs(tilt_deg(images[a]["axis"], up) - tilt_deg(images[b]["axis"], up))
        shifts.append(abs(dz - du))
        if worst is None or abs(dz - du) > worst[0]:
            worst = (abs(dz - du), a, b, dz, du)
    if not shifts:
        print(f"  --- pairs CSV: no matching image names ({missing} missing)")
        return {}
    s = sorted(shifts)
    print(f"  --- effect on pair set {path.name} ({len(shifts)} pairs, "
          f"{missing} skipped) ---")
    print(f"  |tilt_diff_Z - tilt_diff_up|  max = {s[-1]:.2f}   "
          f"median = {percentile(s, 0.5):.2f}")
    print(f"  worst pair: {worst[1]} / {worst[2]}  "
          f"tilt_diff Z={worst[3]:.2f} -> up={worst[4]:.2f}")
    return {
        "pairs_n": len(shifts),
        "pairs_tiltdiff_shift_max": round(s[-1], 3),
        "pairs_tiltdiff_shift_median": round(percentile(s, 0.5), 3),
    }


def main():
    args = parse_args()
    labels = args.labels if args.labels else [
        Path(p).parts[-4] if len(Path(p).parts) >= 4 else f"scene{i}"
        for i, p in enumerate(args.scene_paths)]
    if len(labels) != len(args.scene_paths):
        raise SystemExit("--labels must have one entry per --scene_paths")
    pairs = args.pairs_csv if args.pairs_csv else [None] * len(args.scene_paths)
    if len(pairs) != len(args.scene_paths):
        raise SystemExit("--pairs_csv must have one entry per --scene_paths")

    rows = [analyse_scene(l, p, args, c)
            for l, p, c in zip(labels, args.scene_paths, pairs)]

    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print(f"{'scene':>8} {'up2trim/Z':>10} {'raw/trim':>9} {'rmsK/ext':>9} "
          f"{'skew':>6} {'tiltshift':>10} {'nadir Z/up':>12}")
    for r in rows:
        print(f"{r['scene']:>8} {r['up2_trim_angle_to_Z']:>10.2f} "
              f"{r['raw_vs_trim_deg']:>9.2f} {r['rms_over_extent']:>9.4f} "
              f"{r['residual_skew']:>6.2f} {r['tilt_shift_max']:>10.2f} "
              f"{str(r['n_nadir_Z']) + '/' + str(r['n_nadir_up']):>12}")
    print("\nReading the summary:")
    print("  up2trim/Z small (< ~2 deg) and rmsK/ext small -> Z is a valid up.")
    print("  raw/trim large -> the plain fit was pulled by structure; trust trim.")
    print("  tiltshift large -> tilt values depend on the up choice; do not")
    print("  rely on tilt-based labels for that scene without more evidence.")

    if args.out_csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
