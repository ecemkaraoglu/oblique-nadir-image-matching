import argparse
import csv
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

VERSION = "select_pairs_v2.py (geometry-corrected, view_angle binning)"


def parse_args():
    p = argparse.ArgumentParser(description="Oblique-nadir pair selection v2")
    p.add_argument("--scene_path",     required=True)
    p.add_argument("--scene",          default="scene",
                   help="Scene label used in the output filename")
    p.add_argument("--output_dir",     default="pairs_v2")
    p.add_argument("--tag",            default="",
                   help="Optional suffix, e.g. p20 or hard")
    p.add_argument("--up",             nargs=3, type=float, default=None,
                   metavar=("UX", "UY", "UZ"),
                   help="Scene up vector from find_true_up.py; defaults to Z")
    p.add_argument("--nadir_thresh",   type=float, default=10.0)
    p.add_argument("--oblique_max",    type=float, default=None,
                   help="Optional upper bound on oblique tilt (deg)")
    p.add_argument("--oblique_thresh", type=float, default=12.0,
                   help="tilt >= this => oblique (gap between nadir/oblique)")
    p.add_argument("--min_distance",   type=float, default=10.0)
    p.add_argument("--max_distance",   type=float, default=150.0)
    p.add_argument("--min_covis",      type=float, default=0.1)
    p.add_argument("--max_covis",       type=float, default=None,
                   help="Optional upper bound on covis_score")
    p.add_argument("--min_shared_pts", type=int,   default=50)
    p.add_argument("--view_angle_min", type=float, default=0.0,
                   help="Keep only pairs with view_angle >= this (deg)")
    p.add_argument("--n_bins",         type=int,   default=5,
                   help="Number of equal-width view_angle bins over data range")
    p.add_argument("--per_bin",        type=int,   default=10)
    p.add_argument("--no_bins",        action="store_true",
                   help="Skip binning; draw --max_pairs at random from the pool")
    p.add_argument("--max_pairs",      type=int,   default=95,
                   help="Number of pairs to draw at random when --no_bins is set")
    p.add_argument("--max_parallax_pts", type=int, default=300,
                   help="Shared points sampled per pair for the parallax median")
    p.add_argument("--skip_up_looking", action="store_true",
                   help="Drop images with tilt > 90 deg instead of aborting")
    p.add_argument("--seed",           type=int,   default=42)
    return p.parse_args()


def clamp_cos(c):
    return max(-1.0, min(1.0, c))


def normalize(v):
    n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    return [v[0]/n, v[1]/n, v[2]/n] if n > 0 else [0.0, 0.0, 0.0]


def quaternion_to_rotation(qw, qx, qy, qz):
    n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
    return [
        [1-2*(qy**2+qz**2), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx**2+qz**2), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx**2+qy**2)],
    ]


def camera_center(R, t):
    return [-sum(R[j][i]*t[j] for j in range(3)) for i in range(3)]


def view_angle_deg(v1, v2):
    return math.degrees(math.acos(clamp_cos(v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2])))


def relative_angle_deg(R1, R2):
    tr = sum(sum(R1[k][i]*R2[k][i] for k in range(3)) for i in range(3))
    return math.degrees(math.acos(clamp_cos((tr - 1.0) / 2.0)))


def parallax_angle_deg(C1, C2, pts):
    angs = []
    for P in pts:
        r1 = (P[0]-C1[0], P[1]-C1[1], P[2]-C1[2])
        r2 = (P[0]-C2[0], P[1]-C2[1], P[2]-C2[2])
        n1 = math.sqrt(r1[0]**2 + r1[1]**2 + r1[2]**2)
        n2 = math.sqrt(r2[0]**2 + r2[1]**2 + r2[2]**2)
        if n1 <= 0 or n2 <= 0:
            continue
        c = (r1[0]*r2[0] + r1[1]*r2[1] + r1[2]*r2[2]) / (n1 * n2)
        angs.append(math.degrees(math.acos(clamp_cos(c))))
    if not angs:
        return 0.0
    angs.sort()
    m = len(angs) // 2
    return angs[m] if len(angs) % 2 else 0.5 * (angs[m-1] + angs[m])


def twist_from_swing_twist(theta_rel, theta_view):
    denom = math.cos(math.radians(theta_view) / 2.0)
    if denom <= 1e-9:
        return float("nan")
    c = clamp_cos(math.cos(math.radians(theta_rel) / 2.0) / denom)
    return math.degrees(2.0 * math.acos(c))


def load_images_txt(images_txt, nadir_dir):
    images = {}
    with open(images_txt, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    i = 0
    while i < len(lines) - 1:
        parts = lines[i].split()
        qw, qx, qy, qz = (float(parts[1]), float(parts[2]),
                          float(parts[3]), float(parts[4]))
        t = [float(parts[5]), float(parts[6]), float(parts[7])]
        cam_id = int(parts[8])
        name = parts[9]

        R = quaternion_to_rotation(qw, qx, qy, qz)
        C = camera_center(R, t)

        v = [R[2][0], R[2][1], R[2][2]]
        tilt = math.degrees(math.acos(clamp_cos(
            v[0]*nadir_dir[0] + v[1]*nadir_dir[1] + v[2]*nadir_dir[2])))

        obs_parts = lines[i+1].split()
        point3d_ids = set()
        for j in range(2, len(obs_parts), 3):
            pid = int(obs_parts[j])
            if pid != -1:
                point3d_ids.add(pid)

        images[name] = {"R": R, "C": C, "v": v, "cam_id": cam_id,
                        "tilt": tilt, "point3d_ids": point3d_ids}
        i += 2
    return images


def load_points3d_txt(points_txt):
    pts = {}
    with open(points_txt, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            pts[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
    return pts


def make_covis(images):
    pt_counts = {n: len(v["point3d_ids"]) for n, v in images.items()}

    def covis(a, b):
        shared_ids = images[a]["point3d_ids"] & images[b]["point3d_ids"]
        denom = min(pt_counts[a], pt_counts[b])
        return shared_ids, (len(shared_ids) / denom if denom > 0 else 0.0)
    return covis


def describe(vals):
    if not vals:
        return "n/a"
    s = sorted(vals)
    mid = s[len(s)//2] if len(s) % 2 else 0.5*(s[len(s)//2 - 1] + s[len(s)//2])
    return (f"min={s[0]:.1f} median={mid:.1f} max={s[-1]:.1f} "
            f"mean={sum(s)/len(s):.1f}")


def main():
    args = parse_args()
    rng_pairs = random.Random(args.seed)
    rng_parallax = random.Random(args.seed + 1)
    log = []

    def say(msg=""):
        print(msg)
        log.append(msg)

    if args.up is not None:
        if math.sqrt(sum(c*c for c in args.up)) < 1e-9:
            raise SystemExit("ERROR: --up is the zero vector; pass a real "
                             "direction (see find_true_up.py).")
        up = normalize(args.up)
    else:
        up = [0.0, 0.0, 1.0]
    nadir_dir = [-up[0], -up[1], -up[2]]
    z_off = math.degrees(math.acos(clamp_cos(up[2])))

    say(VERSION)
    if args.up:
        say(f"Up vector (given): [{up[0]:+.4f} {up[1]:+.4f} {up[2]:+.4f}]  "
            f"{z_off:.2f} deg from world Z")
    else:
        say("WARNING: using default up = [0, 0, 1]; not scene-estimated.")
        say("         Run find_true_up.py and pass --up for a new scene.")
    say(f"Nadir reference direction: "
        f"[{nadir_dir[0]:+.4f} {nadir_dir[1]:+.4f} {nadir_dir[2]:+.4f}]")

    scene_path = Path(args.scene_path)
    sparse_dir = scene_path / "sparse-txt"

    say("\nLoading images.txt ...")
    images = load_images_txt(sparse_dir / "images.txt", nadir_dir)
    say(f"  Loaded {len(images)} images.")
    up_looking = [n for n, v in images.items() if v["tilt"] > 90.0]
    say(f"  Images with tilt > 90 deg (looking away from the ground): "
        f"{len(up_looking)}   [should be 0]")
    if up_looking:
        if args.skip_up_looking:
            for n in up_looking:
                del images[n]
            say(f"  --skip_up_looking: dropped {len(up_looking)} of them.")
        else:
            raise SystemExit(
                f"ERROR: {len(up_looking)} images look away from the ground "
                f"(e.g. {up_looking[0]}).\n"
                "       The reference direction or the reconstruction needs "
                "investigating.\n"
                "       Pass --skip_up_looking to drop them and continue.")

    say("Loading points3D.txt ...")
    points3d = load_points3d_txt(sparse_dir / "points3D.txt")
    say(f"  Loaded {len(points3d)} 3D points.")

    covis = make_covis(images)

    nadir   = {n: v for n, v in images.items() if v["tilt"] <= args.nadir_thresh}
    oblique = {n: v for n, v in images.items() if v["tilt"] >= args.oblique_thresh
               and (args.oblique_max is None or v["tilt"] <= args.oblique_max)}
    say(f"  Nadir (<= {args.nadir_thresh} deg): {len(nadir)}")
    ob_range = (f">= {args.oblique_thresh} deg" if args.oblique_max is None
                else f"{args.oblique_thresh}-{args.oblique_max} deg")
    say(f"  Oblique ({ob_range}): {len(oblique)}")
    say(f"  (gap {args.nadir_thresh}-{args.oblique_thresh} deg excluded from both)")
    if args.view_angle_min > 0:
        say(f"  Difficulty floor: keeping only pairs with view_angle >= "
            f"{args.view_angle_min} deg")

    all_candidates = []
    checked = passed = 0
    for ob_name, ob in oblique.items():
        for na_name, na in nadir.items():
            checked += 1
            dx = ob["C"][0]-na["C"][0]
            dy = ob["C"][1]-na["C"][1]
            dz = ob["C"][2]-na["C"][2]
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dist < args.min_distance or dist > args.max_distance:
                continue
            va = view_angle_deg(ob["v"], na["v"])
            if va < args.view_angle_min:
                continue
            shared_ids, cv = covis(ob_name, na_name)
            if len(shared_ids) < args.min_shared_pts or cv < args.min_covis:
                continue
            if args.max_covis is not None and cv > args.max_covis:
                continue

            ids = sorted(shared_ids)
            if len(ids) > args.max_parallax_pts:
                ids = rng_parallax.sample(ids, args.max_parallax_pts)
            pts = [points3d[i] for i in ids if i in points3d]
            px = parallax_angle_deg(ob["C"], na["C"], pts)

            passed += 1
            all_candidates.append({
                "img_oblique":      ob_name,
                "img_nadir":        na_name,
                "tilt_oblique":     round(ob["tilt"], 2),
                "tilt_nadir":       round(na["tilt"], 2),
                "view_angle":       round(va, 2),
                "relative_angle":   round(relative_angle_deg(ob["R"], na["R"]), 2),
                "parallax_angle":   round(px, 3),
                "distance":         round(dist, 2),
                "shared_pts":       len(shared_ids),
                "covis_score":      round(cv, 4),
                "legacy_tilt_diff": round(abs(ob["tilt"] - na["tilt"]), 2),
            })

    say(f"  Checked {checked} combos, {passed} passed all filters.\n")

    if not all_candidates:
        say("No valid candidates.")
        return

    if args.no_bins:
        take = min(args.max_pairs, len(all_candidates))
        selected = rng_pairs.sample(all_candidates, take)
        say(f"Flat random sampling (no bins): {take} of "
            f"{len(all_candidates)} valid pairs drawn at random.")
    else:
        vas_all = [c["view_angle"] for c in all_candidates]
        lo_data, hi_data = min(vas_all), max(vas_all)
        n_bins = args.n_bins
        width = (hi_data - lo_data) / n_bins if hi_data > lo_data else 1.0
        edges = [(lo_data + k*width, lo_data + (k+1)*width) for k in range(n_bins)]
        bin_candidates = defaultdict(list)
        for c in all_candidates:
            va = c["view_angle"]
            for bi, (lo, hi) in enumerate(edges):
                if (lo <= va < hi) or (bi == n_bins-1 and va <= hi + 1e-9):
                    bin_candidates[(lo, hi)].append(c)
                    break
        say("view_angle bins and how many we will sample (random):")
        selected = []
        for lo, hi in edges:
            cands = bin_candidates.get((lo, hi), [])
            take = min(args.per_bin, len(cands))
            chosen = rng_pairs.sample(cands, take) if take > 0 else []
            selected.extend(chosen)
            say(f"  {lo:4.0f}-{hi:<4.0f} deg : {len(cands):4d} available -> "
                f"{take:3d} sampled")

    say(f"\nSelected {len(selected)} pairs total.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"selected_pairs_{args.scene}" + (f"_{args.tag}" if args.tag else "")
    out_path = out_dir / f"{stem}.csv"
    fieldnames = ["img_oblique", "img_nadir", "tilt_oblique", "tilt_nadir",
                  "view_angle", "relative_angle", "parallax_angle",
                  "distance", "shared_pts", "covis_score", "legacy_tilt_diff"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    say(f"Saved: {out_path}")

    if selected:
        va = [p["view_angle"] for p in selected]
        ra = [p["relative_angle"] for p in selected]
        px = [p["parallax_angle"] for p in selected]
        ltd = [p["legacy_tilt_diff"] for p in selected]
        cvs = [p["covis_score"] for p in selected]
        twists = [r for r in (twist_from_swing_twist(a, b)
                              for a, b in zip(ra, va)) if r == r]
        say("\nSelected-set statistics (deg):")
        say(f"  view_angle       : {describe(va)}")
        say(f"  relative_angle   : {describe(ra)}")
        say(f"  parallax_angle   : {describe(px)}")
        say(f"  legacy_tilt_diff : {describe(ltd)}")
        say(f"  covis_score      : mean={sum(cvs)/len(cvs):.3f}")
        say(f"  twist about optical axis (diagnostic only): {describe(twists)}")

    meta_path = out_dir / f"{stem}.meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"# {VERSION}\n")
        f.write(f"# generated: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"# csv: {out_path.name}\n#\n")
        f.write("# parameters\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"{k} = {v}\n")
        f.write(f"up_used = {up}\n")
        f.write(f"nadir_dir_used = {nadir_dir}\n")
        f.write(f"up_offset_from_Z_deg = {z_off:.4f}\n")
        f.write("\n# run log\n")
        f.write("\n".join(log) + "\n")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()
