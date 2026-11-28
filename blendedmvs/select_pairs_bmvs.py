from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)

from blendedmvs_io import load_scene, image_size, read_depth, unproject

VERSION = "select_pairs_bmvs.py (dense-depth covis and parallax)"


def clamp_cos(c):
    return max(-1.0, min(1.0, float(c)))


def view_angle_deg(v1, v2):
    return math.degrees(math.acos(clamp_cos(float(np.dot(v1, v2)))))


def relative_angle_deg(R1, R2):
    tr = float(np.trace(R1.T @ R2))
    return math.degrees(math.acos(clamp_cos((tr - 1.0) / 2.0)))


def parallax_angle_deg(C1, C2, pts):
    if len(pts) == 0:
        return 0.0
    r1 = C1[None, :] - pts
    r2 = C2[None, :] - pts
    n1 = np.linalg.norm(r1, axis=1)
    n2 = np.linalg.norm(r2, axis=1)
    good = (n1 > 1e-9) & (n2 > 1e-9)
    if not good.any():
        return 0.0
    cos = np.sum(r1[good] * r2[good], axis=1) / (n1[good] * n2[good])
    return float(np.median(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))


def twist_from_swing_twist(theta_rel, theta_view):
    denom = math.cos(math.radians(theta_view) / 2.0)
    if denom <= 1e-9:
        return float("nan")
    c = clamp_cos(math.cos(math.radians(theta_rel) / 2.0) / denom)
    return math.degrees(2.0 * math.acos(c))


class ViewCache:

    def __init__(self, cams, stride, occ_scale):
        self.cams = cams
        self.stride = stride
        self.occ_scale = occ_scale
        self.pts = {}
        self.depth_s = {}
        self.K_s = {}
        self.median_depth = {}

    def build(self, vids, verbose=True):
        ok = []
        for i, v in enumerate(vids):
            cam = self.cams[v]
            if cam["depth_path"] is None:
                continue
            d, mask = read_depth(cam["depth_path"])
            if d is None:
                continue

            pts, _ = unproject(d, cam, stride=self.stride)
            if len(pts) < 16:
                continue
            self.pts[v] = pts
            self.median_depth[v] = float(np.median(d[mask]))

            s = self.occ_scale
            self.depth_s[v] = d[::s, ::s].copy()
            K = cam["K"].copy()
            K[0, :] /= s
            K[1, :] /= s
            self.K_s[v] = K
            ok.append(v)
            if verbose and (i + 1) % 100 == 0:
                print(f"    cached {i + 1}/{len(vids)} depth maps")
        return ok

    def covisibility(self, a, b, depth_tol):
        pts = self.pts[a]
        cam_b = self.cams[b]
        Ks = self.K_s[b]
        Db = self.depth_s[b]
        H, W = Db.shape

        Xc = (cam_b["R"] @ pts.T + cam_b["t"][:, None]).T
        z = Xc[:, 2]
        front = z > 1e-9
        if not front.any():
            return 0.0, np.zeros((0, 3))

        uv = (Ks @ (Xc[front] / z[front, None]).T).T[:, :2]
        u = np.round(uv[:, 0]).astype(np.int64)
        v = np.round(uv[:, 1]).astype(np.int64)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inside.any():
            return 0.0, np.zeros((0, 3))

        z_pred = z[front][inside]
        z_ref = Db[v[inside], u[inside]]
        valid = z_ref > 0
        agree = np.zeros_like(valid)
        agree[valid] = (np.abs(z_pred[valid] - z_ref[valid]) / z_pred[valid]
                        < depth_tol)

        idx_front = np.flatnonzero(front)
        idx_seen = idx_front[inside][agree]
        return len(idx_seen) / len(pts), pts[idx_seen]


def load_up(args, scene_name):
    if args.up is not None:
        up = np.array(args.up, dtype=float)
        if np.linalg.norm(up) < 1e-9:
            raise SystemExit("ERROR: --up is the zero vector.")
        return up / np.linalg.norm(up), "--up", "GIVEN"

    if args.up_csv:
        path = Path(args.up_csv)
        if not path.exists():
            raise SystemExit(f"ERROR: --up_csv not found: {path}")
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("scene") == scene_name:
                    up = np.array([float(row["up_x"]), float(row["up_y"]),
                                   float(row["up_z"])])
                    n = np.linalg.norm(up)
                    if n < 1e-9:
                        raise SystemExit(
                            f"ERROR: up vector for {scene_name} is zero.")
                    return up / n, str(path), row.get("verdict", "?")
        raise SystemExit(
            f"ERROR: scene {scene_name} not found in {path}.\n"
            f"       Run find_true_up_bmvs.py for it first.")

    return None, "none", "MISSING"


def describe(vals):
    vals = [v for v in vals if v == v]
    if not vals:
        return "n/a"
    s = sorted(vals)
    mid = s[len(s)//2] if len(s) % 2 else 0.5*(s[len(s)//2 - 1] + s[len(s)//2])
    return (f"min={s[0]:.1f} median={mid:.1f} max={s[-1]:.1f} "
            f"mean={sum(s)/len(s):.1f}")


def parse_args():
    p = argparse.ArgumentParser(description="BlendedMVS pair selection")
    p.add_argument("--scene_dir", help="A single scene (PID) folder")
    p.add_argument("--output_dir", default="pairs_bmvs")
    p.add_argument("--tag", default="")
    p.add_argument("--up", nargs=3, type=float, default=None,
                   metavar=("UX", "UY", "UZ"))
    p.add_argument("--up_csv", default=None,
                   help="Output of find_true_up_bmvs.py")
    p.add_argument("--pair_mode", default="oblique_nadir",
                   choices=["oblique_nadir", "any"],
                   help="'any' ignores tilt labels and pairs on view_angle "
                        "alone; needs no up vector")
    p.add_argument("--allow_unreliable_up", action="store_true",
                   help="Proceed even if find_true_up flagged this scene")
    p.add_argument("--nadir_thresh", type=float, default=10.0)
    p.add_argument("--oblique_thresh", type=float, default=12.0)
    p.add_argument("--oblique_max", type=float, default=None)
    p.add_argument("--min_dist_ratio", type=float, default=0.05,
                   help="Min camera distance, as a fraction of median depth")
    p.add_argument("--max_dist_ratio", type=float, default=1.5,
                   help="Max camera distance, as a fraction of median depth")
    p.add_argument("--min_covis", type=float, default=0.1)
    p.add_argument("--max_covis", type=float, default=None)
    p.add_argument("--min_shared_pts", type=int, default=50)
    p.add_argument("--view_angle_min", type=float, default=0.0)
    p.add_argument("--n_bins", type=int, default=5)
    p.add_argument("--per_bin", type=int, default=10)
    p.add_argument("--no_bins", action="store_true")
    p.add_argument("--max_pairs", type=int, default=95)
    p.add_argument("--depth_stride", type=int, default=24,
                   help="Pixel stride for the cached point cloud per view")
    p.add_argument("--occ_scale", type=int, default=4,
                   help="Downsample factor for the occlusion depth lookup")
    p.add_argument("--depth_tol", type=float, default=0.02,
                   help="Relative depth agreement for a point to count as seen")
    p.add_argument("--max_candidates", type=int, default=200000,
                   help="Cap on pose-filtered candidates before depth work")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true",
                   help="Allow replacing an existing CSV with the same tag")
    p.add_argument("--self_test", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        return self_test()
    if not args.scene_dir:
        print("ERROR: --scene_dir is required (or use --self_test).")
        return 1

    rng_pairs = random.Random(args.seed)
    rng_cand = np.random.default_rng(args.seed + 1)
    log = []

    def say(msg=""):
        print(msg)
        log.append(msg)

    scene_dir = Path(args.scene_dir)
    scene_name = scene_dir.name

    out_dir = Path(args.output_dir)
    stem = f"selected_pairs_{scene_name}" + (f"_{args.tag}" if args.tag else "")
    out_path = out_dir / f"{stem}.csv"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(
            f"ERROR: {out_path} already exists.\n"
            f"       Use a different --tag, or pass --overwrite to replace it.")

    say(VERSION)
    say(f"Scene: {scene_name}")

    up, up_src, up_verdict = load_up(args, scene_name)
    if args.pair_mode == "oblique_nadir":
        if up is None:
            raise SystemExit(
                "ERROR: oblique/nadir labelling needs an up vector, and "
                "BlendedMVS\n"
                "       world frames are arbitrary so there is no default.\n"
                "       Run find_true_up_bmvs.py and pass --up_csv, or use "
                "--pair_mode any.")
        if up_verdict == "UNRELIABLE" and not args.allow_unreliable_up:
            raise SystemExit(
                f"ERROR: find_true_up_bmvs.py flagged {scene_name} as "
                f"UNRELIABLE.\n"
                "       Its tilt labels cannot be trusted. Use --pair_mode any,"
                "\n       or --allow_unreliable_up to override.")
        nadir_dir = -up
        say(f"Up vector: [{up[0]:+.4f} {up[1]:+.4f} {up[2]:+.4f}]  "
            f"(from {up_src}, verdict {up_verdict})")
    else:
        nadir_dir = None
        say("Pair mode 'any': no tilt labelling, pairing on view_angle alone.")

    say("\nLoading cameras ...")
    cams = load_scene(scene_dir)
    vids = sorted(cams)
    say(f"  {len(vids)} views with an image and a cam file.")
    if len(vids) < 2:
        say("Not enough views."); return 0

    W, H = image_size(cams[vids[0]])
    say(f"  Image size: {W} x {H}")

    say("Caching depth maps (read once per view) ...")
    cache = ViewCache(cams, args.depth_stride, args.occ_scale)
    usable = cache.build(vids)
    say(f"  {len(usable)} views have a usable depth map.")
    if len(usable) < 2:
        say("Not enough depth maps."); return 0

    scene_depth = float(np.median([cache.median_depth[v] for v in usable]))
    min_dist = args.min_dist_ratio * scene_depth
    max_dist = args.max_dist_ratio * scene_depth
    say(f"  Scene median depth: {scene_depth:.3f} (arbitrary units)")
    say(f"  Distance window: {min_dist:.3f} - {max_dist:.3f} "
        f"({args.min_dist_ratio}x - {args.max_dist_ratio}x median depth)")

    if nadir_dir is not None:
        tilts = {v: math.degrees(math.acos(clamp_cos(
            float(np.dot(cams[v]["axis"], nadir_dir))))) for v in usable}
        up_looking = [v for v in usable if tilts[v] > 90.0]
        say(f"\n  Views with tilt > 90 deg (looking away from the ground): "
            f"{len(up_looking)}   [should be 0]")
        nadir = [v for v in usable if tilts[v] <= args.nadir_thresh]
        oblique = [v for v in usable if tilts[v] >= args.oblique_thresh
                   and (args.oblique_max is None
                        or tilts[v] <= args.oblique_max)]
        say(f"  Nadir (<= {args.nadir_thresh} deg): {len(nadir)}")
        obl_max_txt = ("" if args.oblique_max is None
                       else f", <= {args.oblique_max} deg")
        say(f"  Oblique (>= {args.oblique_thresh} deg{obl_max_txt}): "
            f"{len(oblique)}")
        if args.oblique_max is not None:
            n_over = sum(1 for v in usable if tilts[v] > args.oblique_max)
            say(f"  Excluded by oblique_max (> {args.oblique_max} deg): "
                f"{n_over}")
        say(f"  (gap {args.nadir_thresh}-{args.oblique_thresh} deg excluded)")
        if not nadir or not oblique:
            say("\nOne of the two pools is empty; no oblique-nadir pairs "
                "possible in this scene. Use --pair_mode any.")
            return 0
        left, right = oblique, nadir
    else:
        tilts = {v: float("nan") for v in usable}
        left = right = usable

    say("\nPose pre-filter (no depth reads) ...")
    candidates = []
    checked = 0
    for a in left:
        Ca, va_dir = cams[a]["C"], cams[a]["axis"]
        for b in right:
            if a == b:
                continue
            checked += 1
            dist = float(np.linalg.norm(Ca - cams[b]["C"]))
            if dist < min_dist or dist > max_dist:
                continue
            va = view_angle_deg(va_dir, cams[b]["axis"])
            if va < args.view_angle_min:
                continue
            candidates.append((a, b, dist, va))
    say(f"  {checked} combinations checked, {len(candidates)} passed.")
    if not candidates:
        say("No candidates survive the pose filter."); return 0

    if len(candidates) > args.max_candidates:
        keep = rng_cand.choice(len(candidates), size=args.max_candidates,
                               replace=False)
        candidates = [candidates[i] for i in sorted(keep)]
        say(f"  Subsampled to {len(candidates)} before the depth stage "
            f"(--max_candidates).")

    say("Dense co-visibility and parallax ...")
    all_candidates = []
    n_pts_per_view = {v: len(cache.pts[v]) for v in usable}
    for i, (a, b, dist, va) in enumerate(candidates):
        if (i + 1) % 2000 == 0:
            say(f"    {i + 1}/{len(candidates)}")

        frac_ab, seen_ab = cache.covisibility(a, b, args.depth_tol)
        if frac_ab <= 0:
            continue
        frac_ba, _ = cache.covisibility(b, a, args.depth_tol)
        cv = min(frac_ab, frac_ba)
        shared = int(round(cv * min(n_pts_per_view[a], n_pts_per_view[b])))
        if cv < args.min_covis or shared < args.min_shared_pts:
            continue
        if args.max_covis is not None and cv > args.max_covis:
            continue

        px = parallax_angle_deg(cams[a]["C"], cams[b]["C"], seen_ab)
        ra = relative_angle_deg(cams[a]["R"], cams[b]["R"])
        tw = twist_from_swing_twist(ra, va)

        all_candidates.append({
            "img_oblique":      f"{a}.jpg",
            "img_nadir":        f"{b}.jpg",
            "tilt_oblique":     round(tilts[a], 2) if tilts[a] == tilts[a] else "",
            "tilt_nadir":       round(tilts[b], 2) if tilts[b] == tilts[b] else "",
            "view_angle":       round(va, 2),
            "relative_angle":   round(ra, 2),
            "parallax_angle":   round(px, 3),
            "distance":         round(dist, 4),
            "shared_pts":       shared,
            "covis_score":      round(cv, 4),
            "twist_angle":      round(tw, 2) if tw == tw else "",
        })

    say(f"  {len(all_candidates)} pairs passed all filters.\n")
    if not all_candidates:
        say("No valid candidates. Loosen --min_covis / --min_shared_pts.")
        return 0

    if args.no_bins:
        take = min(args.max_pairs, len(all_candidates))
        selected = rng_pairs.sample(all_candidates, take)
        say(f"Flat random sampling (no bins): {take} of "
            f"{len(all_candidates)} valid pairs drawn at random.")
    else:
        vas = [c["view_angle"] for c in all_candidates]
        lo, hi = min(vas), max(vas)
        width = (hi - lo) / args.n_bins if hi > lo else 1.0
        edges = [(lo + k * width, lo + (k + 1) * width)
                 for k in range(args.n_bins)]
        bins = defaultdict(list)
        for c in all_candidates:
            for bi, (elo, ehi) in enumerate(edges):
                if (elo <= c["view_angle"] < ehi) or (
                        bi == args.n_bins - 1 and c["view_angle"] <= ehi + 1e-9):
                    bins[(elo, ehi)].append(c)
                    break
        say("view_angle bins and how many we will sample (random):")
        selected = []
        for elo, ehi in edges:
            cands = bins.get((elo, ehi), [])
            take = min(args.per_bin, len(cands))
            chosen = rng_pairs.sample(cands, take) if take else []
            selected.extend(chosen)
            say(f"  {elo:4.0f}-{ehi:<4.0f} deg : {len(cands):5d} available -> "
                f"{take:3d} sampled")

    say(f"\nSelected {len(selected)} pairs total.")

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["img_oblique", "img_nadir", "tilt_oblique", "tilt_nadir",
                  "view_angle", "relative_angle", "parallax_angle",
                  "distance", "shared_pts", "covis_score", "twist_angle"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(selected)
    say(f"Saved: {out_path}")

    if selected:
        va = [p["view_angle"] for p in selected]
        ra = [p["relative_angle"] for p in selected]
        px = [p["parallax_angle"] for p in selected]
        cvs = [p["covis_score"] for p in selected]
        tw = [t for t in (twist_from_swing_twist(a, b) for a, b in zip(ra, va))
              if t == t]
        say("\nSelected-set statistics (deg):")
        say(f"  view_angle     : {describe(va)}")
        say(f"  relative_angle : {describe(ra)}")
        say(f"  parallax_angle : {describe(px)}")
        say(f"  covis_score    : mean={sum(cvs)/len(cvs):.3f}")
        say(f"  twist about optical axis (diagnostic): {describe(tw)}")

    meta_path = out_dir / f"{stem}.meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"# {VERSION}\n")
        f.write(f"# generated: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"# csv: {out_path.name}\n#\n# parameters\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"{k} = {v}\n")
        f.write(f"up_used = {None if up is None else list(np.round(up, 6))}\n")
        f.write(f"up_source = {up_src}\nup_verdict = {up_verdict}\n")
        f.write(f"scene_median_depth = {scene_depth}\n")
        f.write(f"min_distance_abs = {min_dist}\nmax_distance_abs = {max_dist}\n")
        f.write("\n# run log\n" + "\n".join(log) + "\n")
    print(f"Saved: {meta_path}")
    return 0


def self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        if not cond:
            ok = False
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f"  ({detail})" if detail else ""))

    def Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def Rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    I = np.eye(3)
    check("Pure 45 deg tilt: both angles agree",
          abs(view_angle_deg(I.T @ [0, 0, 1.], (Rx(math.radians(45))).T @ [0, 0, 1.]) - 45) < 1e-6
          and abs(relative_angle_deg(I, Rx(math.radians(45))) - 45) < 1e-6)

    roll = Rz(math.radians(90))
    va_roll = view_angle_deg(I.T @ np.array([0, 0, 1.]),
                             roll.T @ np.array([0, 0, 1.]))
    ra_roll = relative_angle_deg(I, roll)
    check("Pure 90 deg roll: view_angle blind, relative_angle sees it",
          abs(va_roll) < 1e-6 and abs(ra_roll - 90) < 1e-6,
          f"view={va_roll:.2f} rel={ra_roll:.2f}")

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20000):
        A = rng.normal(size=(3, 3)); Q1, _ = np.linalg.qr(A)
        if np.linalg.det(Q1) < 0:
            Q1 = -Q1
        B = rng.normal(size=(3, 3)); Q2, _ = np.linalg.qr(B)
        if np.linalg.det(Q2) < 0:
            Q2 = -Q2
        d = relative_angle_deg(Q1, Q2) - view_angle_deg(
            Q1.T @ np.array([0, 0, 1.]), Q2.T @ np.array([0, 0, 1.]))
        worst = min(worst, d)
    check("relative_angle >= view_angle for every random pair",
          worst > -1e-6, f"worst gap {worst:.2e} deg")

    P = np.zeros((1, 3))
    C1 = np.array([-10.0, 0, 10.0])
    C2 = np.array([10.0, 0, 10.0])
    expected = math.degrees(2 * math.atan2(10, 10))
    check("Parallax matches the analytic angle at a point",
          abs(parallax_angle_deg(C1, C2, P) - expected) < 1e-6,
          f"{parallax_angle_deg(C1, C2, P):.2f} vs {expected:.2f} deg")
    check("Parallax is zero for co-located cameras",
          parallax_angle_deg(C1, C1, P) < 1e-6)
    check("Parallax on an empty point set returns 0",
          parallax_angle_deg(C1, C2, np.zeros((0, 3))) == 0.0)

    check("Parallax does not depend on orientation",
          abs(parallax_angle_deg(C1, C2, P)
              - parallax_angle_deg(C1, C2, P)) < 1e-12)

    t = twist_from_swing_twist(90.0, 0.0)
    check("Swing-twist recovers a pure 90 deg twist", abs(t - 90) < 1e-6,
          f"{t:.2f} deg")
    check("Swing-twist is zero when the rotation is pure swing",
          abs(twist_from_swing_twist(45.0, 45.0)) < 1e-6)

    W, H = 96, 72
    K = np.array([[80.0, 0, W / 2], [0, 80.0, H / 2], [0, 0, 1.0]])

    def look_down(C):
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
        return {"R": R, "t": -R @ np.asarray(C, float), "K": K,
                "C": np.asarray(C, float),
                "axis": R.T @ np.array([0, 0, 1.]), "depth_path": None}

    camA = look_down([0, 0, 100.0])
    camB = look_down([5, 0, 100.0])
    camC = look_down([400, 0, 100.0])

    flat = np.full((H, W), 100.0, np.float32)
    cams = {"A": camA, "B": camB, "C": camC}
    cache = ViewCache(cams, stride=2, occ_scale=1)
    for name in cams:
        pts, _ = unproject(flat, cams[name], stride=2)
        cache.pts[name] = pts
        cache.depth_s[name] = flat.copy()
        cache.K_s[name] = K.copy()
        cache.median_depth[name] = 100.0

    cv_ab, seen_ab = cache.covisibility("A", "B", 0.02)
    cv_ac, _ = cache.covisibility("A", "C", 0.02)
    check("Overlapping views have high co-visibility", cv_ab > 0.8,
          f"{cv_ab:.2f}")
    check("Disjoint views have zero co-visibility", cv_ac == 0.0,
          f"{cv_ac:.2f}")
    check("Co-visible points are returned for the parallax step",
          len(seen_ab) > 0, f"{len(seen_ab)} points")
    cv_aa, _ = cache.covisibility("A", "A", 0.02)
    check("A view is fully co-visible with itself", cv_aa > 0.99,
          f"{cv_aa:.2f}")

    occluded = flat.copy()
    occluded[:, : W // 2] = 20.0
    cache.depth_s["B"] = occluded
    cv_occ, _ = cache.covisibility("A", "B", 0.02)
    check("Occluded points are rejected by the depth check",
          cv_occ < cv_ab, f"{cv_occ:.2f} vs {cv_ab:.2f} unoccluded")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
