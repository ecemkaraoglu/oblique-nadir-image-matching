import argparse
import csv
import math
import random
import re
from datetime import datetime
from pathlib import Path

VERSION = "select_pairs_hard_v2.py (geometry-corrected, view_angle hardness)"


def parse_args():
    p = argparse.ArgumentParser(description="Hard oblique-nadir pair selection v2")
    p.add_argument("--scene_path",     required=True)
    p.add_argument("--scene",          default=None,
                   help="Scene label used in the output filename. Auto-detected "
                        "from --scene_path when omitted.")
    p.add_argument("--output_dir",     default="pairs_v2")
    p.add_argument("--tag",            default="hardv2",
                   help="Suffix for the filename, e.g. hardv2")
    p.add_argument("--up",             nargs=3, type=float, default=None,
                   metavar=("UX", "UY", "UZ"),
                   help="Scene up vector from find_true_up.py; defaults to Z")
    p.add_argument("--skip_up_looking", action="store_true",
                   help="Drop images with tilt > 90 deg instead of aborting")
    p.add_argument("--nadir_thresh",   type=float, default=10.0)
    p.add_argument("--oblique_thresh", type=float, default=12.0,
                   help="tilt >= this => oblique (gap between nadir/oblique)")
    p.add_argument("--oblique_max",    type=float, default=80.0,
                   help="tilt <= this to stay oblique. Above it the view is "
                        "near-horizontal, outside the oblique-nadir regime.")
    p.add_argument("--min_distance",   type=float, default=10.0)
    p.add_argument("--max_distance",   type=float, default=150.0)
    p.add_argument("--covis_max",      type=float, default=0.01,
                   help="Keep only pairs with covis <= this (low overlap = hard)")
    p.add_argument("--min_covis",      type=float, default=0.0,
                   help="Optional lower bound on covis_score")
    p.add_argument("--min_shared_pts", type=int,   default=10,
                   help="Absolute floor on shared 3D points so pose is solvable")
    p.add_argument("--view_angle_min", type=float, default=0.0,
                   help="Also require view_angle >= this (deg). 0 = off.")
    p.add_argument("--max_pairs",      type=int,   default=60,
                   help="Random pairs to draw from the hard pool")
    p.add_argument("--max_parallax_pts", type=int, default=300,
                   help="Shared points sampled per pair for the parallax median")
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--save",           action="store_true",
                   help="Write the permanent CSV.")
    p.add_argument("--save_temp",      action="store_true",
                   help="Write a TEMPORARY CSV (<stem>_TEMP.csv) for a "
                        "throwaway visual check, and print the delete command.")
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
    return covis, pt_counts


def summarize(name, values):
    if not values:
        return f"  {name}: (none)"
    vs = sorted(values)
    n = len(vs)
    mean = sum(vs) / n
    p25 = vs[int(0.25 * (n - 1))]
    p50 = vs[int(0.50 * (n - 1))]
    p75 = vs[int(0.75 * (n - 1))]
    return (f"  {name}: min={vs[0]:.3g}  p25={p25:.3g}  median={p50:.3g}  "
            f"p75={p75:.3g}  max={vs[-1]:.3g}  mean={mean:.3g}")


def main():
    args = parse_args()
    rng_pairs = random.Random(args.seed)
    rng_parallax = random.Random(args.seed + 1)
    log = []

    def say(msg=""):
        print(msg)
        log.append(msg)

    scene_path = Path(args.scene_path)
    sparse_dir = scene_path / "sparse-txt"

    if args.scene is not None:
        scene_id = args.scene
    else:
        found = re.findall(r"(?<!\d)(\d{4})(?!\d)", str(scene_path))
        uniq = sorted(set(found))
        if len(uniq) != 1:
            raise SystemExit(
                f"ERROR: could not infer a unique scene id from "
                f"'{scene_path}' (found {uniq}). Pass --scene explicitly.")
        scene_id = uniq[0]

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
    say(f"Scene: {scene_id}")
    if args.up:
        say(f"Up vector (given): [{up[0]:+.4f} {up[1]:+.4f} {up[2]:+.4f}]  "
            f"{z_off:.2f} deg from world Z")
    else:
        say("WARNING: using default up = [0, 0, 1]; not scene-estimated.")
        say("         Run find_true_up.py and pass --up for a new scene.")
    say(f"Nadir reference direction: "
        f"[{nadir_dir[0]:+.4f} {nadir_dir[1]:+.4f} {nadir_dir[2]:+.4f}]")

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

    covis, pt_counts = make_covis(images)

    say(summarize("points seen per image", list(pt_counts.values())))

    nadir   = {n: v for n, v in images.items() if v["tilt"] <= args.nadir_thresh}
    oblique = {n: v for n, v in images.items()
               if args.oblique_thresh <= v["tilt"] <= args.oblique_max}
    say(f"  Nadir (<= {args.nadir_thresh} deg): {len(nadir)}")
    say(f"  Oblique ({args.oblique_thresh}-{args.oblique_max} deg): "
        f"{len(oblique)}")
    say(f"  (gap {args.nadir_thresh}-{args.oblique_thresh} deg excluded from both)")
    say(f"\nHARD band: covis <= {args.covis_max}, shared_pts >= "
        f"{args.min_shared_pts}"
        + (f", covis >= {args.min_covis}" if args.min_covis > 0 else "")
        + (f", view_angle >= {args.view_angle_min} deg"
           if args.view_angle_min > 0 else "") + "\n")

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
            if args.view_angle_min > 0 and va < args.view_angle_min:
                continue

            shared_ids, cv = covis(ob_name, na_name)
            if len(shared_ids) < args.min_shared_pts:
                continue
            if cv > args.covis_max:
                continue
            if cv < args.min_covis:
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

    say(f"Checked {checked} combos, {passed} passed the hard band.\n")

    if not all_candidates:
        say("No pairs in this hard band. Loosen --covis_max, --min_shared_pts "
            "or --view_angle_min.")
        return

    say("Distribution of the HARD pool (all passing pairs):")
    say(summarize("view_angle       (deg)", [c["view_angle"] for c in all_candidates]))
    say(summarize("relative_angle   (deg)", [c["relative_angle"] for c in all_candidates]))
    say(summarize("parallax_angle   (deg)", [c["parallax_angle"] for c in all_candidates]))
    say(summarize("legacy_tilt_diff (deg)", [c["legacy_tilt_diff"] for c in all_candidates]))
    say(summarize("covis_score",           [c["covis_score"] for c in all_candidates]))
    say(summarize("shared_pts",            [c["shared_pts"] for c in all_candidates]))
    say(summarize("distance",              [c["distance"] for c in all_candidates]))

    take = min(args.max_pairs, len(all_candidates))
    selected = rng_pairs.sample(all_candidates, take)
    say(f"\nWould select {take} of {len(all_candidates)} hard pairs "
        f"(random, seed {args.seed}).")

    twists = [r for r in (twist_from_swing_twist(c["relative_angle"],
                                                 c["view_angle"])
                          for c in selected) if r == r]
    say(summarize("twist about optical axis (deg, diagnostic)", twists))

    say("\nFirst pairs (row index -> pair):")
    for idx, c in enumerate(selected[:10]):
        say(f"  row {idx:2d}: {c['img_oblique']} <-> {c['img_nadir']}  "
            f"view {c['view_angle']:.1f}  rel {c['relative_angle']:.1f}  "
            f"parallax {c['parallax_angle']:.2f}  "
            f"covis {c['covis_score']:.4f}  shared {c['shared_pts']}")

    if not args.save and not args.save_temp:
        say("\nPREVIEW ONLY -- no CSV written.")
        say("  --save_temp : write a throwaway CSV for a quick visual check.")
        say("  --save      : write the permanent CSV.")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["img_oblique", "img_nadir", "tilt_oblique", "tilt_nadir",
                  "view_angle", "relative_angle", "parallax_angle",
                  "distance", "shared_pts", "covis_score", "legacy_tilt_diff"]

    stem = f"selected_pairs_{scene_id}" + (f"_{args.tag}" if args.tag else "")
    if args.save_temp:
        stem += "_TEMP"
    out_path = out_dir / f"{stem}.csv"

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    say(f"\nSaved: {out_path}")

    meta_path = out_dir / f"{stem}.meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"# {VERSION}\n")
        f.write(f"# generated: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"# csv: {out_path.name}\n#\n")
        f.write("# parameters\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"{k} = {v}\n")
        f.write(f"scene_id_used = {scene_id}\n")
        f.write(f"up_used = {up}\n")
        f.write(f"nadir_dir_used = {nadir_dir}\n")
        f.write(f"up_offset_from_Z_deg = {z_off:.4f}\n")
        f.write("\n# run log\n")
        f.write("\n".join(log) + "\n")
    print(f"Saved: {meta_path}")

    if args.save_temp:
        print("\nThis is a TEMPORARY file. Delete it when you are done:")
        print(f"  del {out_path}")
        print(f"  del {meta_path}")


if __name__ == "__main__":
    main()
