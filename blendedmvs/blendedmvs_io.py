from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

MIN_DEPTH_VALID_RATIO = 0.05


def read_pfm(path):
    path = Path(path)
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header == b"PF":
            color = True
        elif header == b"Pf":
            color = False
        else:
            raise ValueError(f"Not a PFM file (bad magic {header!r}): {path}")

        dim_line = f.readline()
        while dim_line.startswith(b"#"):
            dim_line = f.readline()
        m = re.match(rb"^\s*(\d+)\s+(\d+)\s*$", dim_line)
        if not m:
            raise ValueError(f"Malformed PFM dimensions {dim_line!r}: {path}")
        width, height = int(m.group(1)), int(m.group(2))

        scale = float(f.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        scale = abs(scale)

        n_values = width * height * (3 if color else 1)
        buf = f.read(n_values * 4)
        if len(buf) < n_values * 4:
            raise ValueError(
                f"PFM truncated: expected {n_values * 4} bytes, got {len(buf)}: {path}")

        data = np.frombuffer(buf, dtype=endian + "f4").astype(np.float32)

    data = data.reshape((height, width, 3) if color else (height, width))
    data = np.flipud(data).copy()
    return data, scale


def read_depth(path):
    try:
        depth, _ = read_pfm(path)
    except (ValueError, OSError):
        return None, None

    if depth.ndim == 3:
        depth = depth[..., 0]

    valid = np.isfinite(depth) & (depth > 0)
    if valid.mean() < MIN_DEPTH_VALID_RATIO:
        return None, None
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    return depth, valid


def read_cam(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    tokens = text.split()

    def section_index(name):
        try:
            return tokens.index(name)
        except ValueError:
            raise ValueError(f"'{name}' block missing in {path}")

    i_ext = section_index("extrinsic")
    i_int = section_index("intrinsic")

    ext_vals = [float(x) for x in tokens[i_ext + 1: i_ext + 17]]
    if len(ext_vals) < 16:
        raise ValueError(f"Extrinsic block truncated in {path}")
    E = np.array(ext_vals, dtype=np.float64).reshape(4, 4)

    int_vals = [float(x) for x in tokens[i_int + 1: i_int + 10]]
    if len(int_vals) < 9:
        raise ValueError(f"Intrinsic block truncated in {path}")
    K = np.array(int_vals, dtype=np.float64).reshape(3, 3)

    R = E[:3, :3]
    t = E[:3, 3]
    C = -R.T @ t
    axis = R.T @ np.array([0.0, 0.0, 1.0])
    n = np.linalg.norm(axis)
    if n > 0:
        axis = axis / n

    tail = [float(x) for x in tokens[i_int + 10:]]

    def positive_or_none(idx):
        if idx < len(tail) and np.isfinite(tail[idx]) and tail[idx] > 0:
            return tail[idx]
        return None

    return {
        "R": R, "t": t, "K": K, "C": C, "axis": axis,
        "depth_min":      positive_or_none(0),
        "depth_interval": positive_or_none(1),
        "depth_num":      positive_or_none(2),
        "depth_max":      positive_or_none(3),
    }


def read_pair_txt(path):
    path = Path(path)
    tokens = path.read_text(encoding="utf-8", errors="ignore").split()
    if not tokens:
        return {}

    pairs = {}
    idx = 0
    try:
        n_ref = int(tokens[idx]); idx += 1
    except (ValueError, IndexError):
        return {}

    for _ in range(n_ref):
        if idx >= len(tokens):
            break
        ref = f"{int(tokens[idx]):08d}"; idx += 1
        if idx >= len(tokens):
            break
        n_src = int(tokens[idx]); idx += 1
        srcs = []
        for _ in range(n_src):
            if idx + 1 >= len(tokens):
                break
            src = f"{int(tokens[idx]):08d}"
            score = float(tokens[idx + 1])
            idx += 2
            srcs.append((src, score))
        pairs[ref] = srcs
    return pairs


def list_view_ids(scene_dir):
    scene_dir = Path(scene_dir)
    img_dir = scene_dir / "blended_images"
    cam_dir = scene_dir / "cams"
    if not img_dir.is_dir() or not cam_dir.is_dir():
        return []

    ids = []
    for img in sorted(img_dir.glob("*.jpg")):
        if img.stem.endswith("_masked"):
            continue
        if (cam_dir / f"{img.stem}_cam.txt").exists():
            ids.append(img.stem)
    return ids


def load_scene(scene_dir, skip_empty_images=True):
    scene_dir = Path(scene_dir)
    cams = {}
    for vid in list_view_ids(scene_dir):
        img_path = scene_dir / "blended_images" / f"{vid}.jpg"
        cam_path = scene_dir / "cams" / f"{vid}_cam.txt"
        dep_path = scene_dir / "rendered_depth_maps" / f"{vid}.pfm"

        if skip_empty_images and img_path.stat().st_size == 0:
            continue
        try:
            cam = read_cam(cam_path)
        except ValueError as e:
            print(f"  [skip] {vid}: {e}", file=sys.stderr)
            continue

        cam["view_id"] = vid
        cam["image_path"] = img_path
        cam["depth_path"] = dep_path if dep_path.exists() else None
        cam["width"] = None
        cam["height"] = None
        cams[vid] = cam
    return cams


def image_size(cam):
    if cam["width"] is None:
        from PIL import Image
        with Image.open(cam["image_path"]) as im:
            cam["width"], cam["height"] = im.size
    return cam["width"], cam["height"]


def build_K(cam, resize):
    K = cam["K"].astype(np.float64).copy()
    if resize is None:
        return K
    W, H = image_size(cam)
    sx, sy = resize / W, resize / H
    K[0, :] *= sx
    K[1, :] *= sy
    return K


def get_relative_pose(cam0, cam1):
    R0, t0 = cam0["R"], cam0["t"]
    R1, t1 = cam1["R"], cam1["t"]
    R_rel = R1 @ R0.T
    t_rel = t1 - R_rel @ t0
    n = np.linalg.norm(t_rel)
    if n < 1e-8:
        return None, None
    return R_rel, t_rel / n


def view_angle_deg(cam0, cam1):
    c = float(np.clip(np.dot(cam0["axis"], cam1["axis"]), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def baseline(cam0, cam1):
    return float(np.linalg.norm(cam1["C"] - cam0["C"]))


def project(X_world, cam, K=None):
    X_world = np.asarray(X_world, dtype=np.float64).reshape(-1, 3)
    K = cam["K"] if K is None else K
    Xc = (cam["R"] @ X_world.T + cam["t"][:, None]).T
    valid = Xc[:, 2] > 1e-6
    Xc_safe = np.where(valid[:, None], Xc, 1.0)
    uv = (K @ (Xc_safe / Xc_safe[:, 2:3]).T).T[:, :2]
    return uv, valid


def unproject(depth, cam, K=None, stride=1):
    K = cam["K"] if K is None else K
    d = depth[::stride, ::stride]
    H, W = d.shape
    ys, xs = np.mgrid[0:H, 0:W]
    xs = xs * stride
    ys = ys * stride

    valid = d > 0
    xs, ys, d = xs[valid], ys[valid], d[valid]
    if d.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))

    uv1 = np.stack([xs, ys, np.ones_like(xs)], axis=0).astype(np.float64)
    rays = np.linalg.inv(K) @ uv1
    Xc = rays * d[None, :]
    Xw = cam["R"].T @ (Xc - cam["t"][:, None])
    return Xw.T, np.stack([xs, ys], axis=1).astype(np.float64)


def _write_pfm(path, data, scale=-1.0):
    data = np.asarray(data, dtype=np.float32)
    H, W = data.shape
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{W} {H}\n".encode())
        f.write(f"{scale}\n".encode())
        np.flipud(data).astype("<f4" if scale < 0 else ">f4").tofile(f)


def _look_at(C, target, up=(0.0, 0.0, 1.0)):
    C = np.asarray(C, float)
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    up = np.asarray(up, float)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    t = -R @ C
    return R, t


def _write_cam(path, R, t, K, tail="425.0 2.5 192 905.0"):
    lines = ["extrinsic"]
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = t
    for row in E:
        lines.append(" ".join(f"{v:.9f}" for v in row))
    lines.append("")
    lines.append("intrinsic")
    for row in K:
        lines.append(" ".join(f"{v:.9f}" for v in row))
    lines.append("")
    lines.append(tail)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def self_test():
    import tempfile

    ok = True

    def check(name, condition, detail=""):
        nonlocal ok
        status = "PASS" if condition else "FAIL"
        if not condition:
            ok = False
        print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))

    tmp = Path(tempfile.mkdtemp(prefix="bmvs_selftest_"))
    scene = tmp / "SCENE0"
    (scene / "blended_images").mkdir(parents=True)
    (scene / "cams").mkdir(parents=True)
    (scene / "rendered_depth_maps").mkdir(parents=True)

    W, H = 768, 576
    K = np.array([[600.0, 0.0, W / 2],
                  [0.0, 600.0, H / 2],
                  [0.0, 0.0, 1.0]])

    R0, t0 = _look_at([0, 0, 100], [0, 0, 0])
    R1, t1 = _look_at([60, 0, 80], [0, 0, 0])
    _write_cam(scene / "cams" / "00000000_cam.txt", R0, t0, K)
    _write_cam(scene / "cams" / "00000001_cam.txt", R1, t1, K,
               tail="425.0 2.5")
    (scene / "cams" / "pair.txt").write_text(
        "2\n0\n2 1 0.85 2 0.40\n1\n1 0 0.85\n", encoding="utf-8")

    from PIL import Image
    for vid in ("00000000", "00000001"):
        Image.new("RGB", (W, H), (40, 40, 40)).save(
            scene / "blended_images" / f"{vid}.jpg")
        Image.new("RGB", (W, H), (0, 0, 0)).save(
            scene / "blended_images" / f"{vid}_masked.jpg")

    ramp = np.tile(np.linspace(1.0, 10.0, H, dtype=np.float32)[:, None], (1, W))
    _write_pfm(scene / "rendered_depth_maps" / "00000000.pfm", ramp)
    back, _ = read_pfm(scene / "rendered_depth_maps" / "00000000.pfm")
    check("PFM round-trip preserves values", np.allclose(back, ramp))
    check("PFM row order (top row is the small value)",
          back[0, 0] < back[-1, 0],
          f"top={back[0,0]:.2f} bottom={back[-1,0]:.2f}")

    _write_pfm(scene / "rendered_depth_maps" / "00000001.pfm", ramp, scale=1.0)
    be, _ = read_pfm(scene / "rendered_depth_maps" / "00000001.pfm")
    check("PFM big-endian decodes the same", np.allclose(be, ramp))

    cam0 = read_cam(scene / "cams" / "00000000_cam.txt")
    cam1 = read_cam(scene / "cams" / "00000001_cam.txt")
    check("Extrinsic recovers R", np.allclose(cam0["R"], R0))
    check("Camera center C = -R^T t",
          np.allclose(cam0["C"], [0, 0, 100]),
          f"C={np.round(cam0['C'], 3)}")
    check("Optical axis points from camera toward the scene",
          np.allclose(cam0["axis"], [0, 0, -1]),
          f"axis={np.round(cam0['axis'], 3)}")
    check("4-value depth tail parsed", cam0["depth_max"] == 905.0)
    check("2-value depth tail tolerated",
          cam1["depth_min"] == 425.0 and cam1["depth_max"] is None)

    _write_cam(scene / "cams" / "00000002_cam.txt", R0, t0, K, tail="0.0 -1.0 192 0.0")
    bad = read_cam(scene / "cams" / "00000002_cam.txt")
    check("Non-positive depth range rejected",
          bad["depth_min"] is None and bad["depth_max"] is None)

    pt = read_pair_txt(scene / "cams" / "pair.txt")
    check("pair.txt ids zero-padded", "00000000" in pt)
    check("pair.txt scores read", pt["00000000"][0] == ("00000001", 0.85))
    check("pair.txt tolerates <10 sources", len(pt["00000001"]) == 1)

    cams = load_scene(scene)
    check("Masked images excluded from the view list", set(cams) ==
          {"00000000", "00000001"}, f"got {sorted(cams)}")

    va = view_angle_deg(cams["00000000"], cams["00000001"])
    expected = np.degrees(np.arctan2(60, 80))
    check("view_angle matches the analytic value",
          abs(va - expected) < 1e-6, f"{va:.3f} vs {expected:.3f} deg")

    R_rel, t_dir = get_relative_pose(cams["00000000"], cams["00000001"])
    check("Relative pose is unit-norm in translation",
          abs(np.linalg.norm(t_dir) - 1.0) < 1e-9)
    check("R_rel composes back to R1",
          np.allclose(R_rel @ cams["00000000"]["R"], cams["00000001"]["R"]))

    pts = np.array([[0, 0, 0], [10, -5, 2], [-20, 8, -3], [5, 5, 1]], float)
    uv0, v0 = project(pts, cams["00000000"])
    check("All test points project in front of camera 0", v0.all())

    depth = np.zeros((H, W), np.float32)
    Xc = (cams["00000000"]["R"] @ pts.T + cams["00000000"]["t"][:, None]).T
    for (u, v), z in zip(uv0, Xc[:, 2]):
        depth[int(round(v)), int(round(u))] = z
    Xw, px = unproject(depth, cams["00000000"])
    uv_again, _ = project(Xw, cams["00000000"])
    err = np.linalg.norm(uv_again - px, axis=1)
    check("unproject/project round-trip is sub-pixel",
          err.max() < 1e-6, f"max={err.max():.2e} px")

    uv1, _ = project(pts, cams["00000001"])
    Xc1_direct = (cams["00000001"]["R"] @ pts.T + cams["00000001"]["t"][:, None]).T
    Xc1_via_rel = (R_rel @ Xc.T).T + (
        cams["00000001"]["t"] - R_rel @ cams["00000000"]["t"])
    check("R_rel/t_rel transport points between camera frames",
          np.allclose(Xc1_direct, Xc1_via_rel))

    Ks = build_K(cams["00000000"], resize=512)
    check("build_K scales x and y independently",
          np.isclose(Ks[0, 0], 600.0 * 512 / W) and
          np.isclose(Ks[1, 1], 600.0 * 512 / H))
    check("build_K(None) returns unscaled K",
          np.allclose(build_K(cams["00000000"], None), K))

    (scene / "rendered_depth_maps" / "00000003.pfm").write_bytes(b"")
    d, m = read_depth(scene / "rendered_depth_maps" / "00000003.pfm")
    check("Empty PFM returns None instead of raising", d is None)

    zeros = np.zeros((H, W), np.float32)
    _write_pfm(scene / "rendered_depth_maps" / "00000004.pfm", zeros)
    d, m = read_depth(scene / "rendered_depth_maps" / "00000004.pfm")
    check("All-zero depth map treated as empty", d is None)

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


def inspect(scene_dir):
    scene_dir = Path(scene_dir)
    print(f"Scene: {scene_dir.name}")

    cams = load_scene(scene_dir)
    print(f"  Usable views      : {len(cams)}")
    if not cams:
        print("  Nothing to inspect."); return

    vids = sorted(cams)
    first = cams[vids[0]]
    W, H = image_size(first)
    print(f"  Image size        : {W} x {H}")
    print(f"  Intrinsics (view 0):")
    for row in first["K"]:
        print("      " + "  ".join(f"{v:10.3f}" for v in row))

    centers = np.stack([cams[v]["C"] for v in vids])
    extent = centers.max(axis=0) - centers.min(axis=0)
    print(f"  Camera-center extent (arbitrary units): "
          f"{extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.1f}")

    sub = vids[:: max(1, len(vids) // 40)]
    angles = [view_angle_deg(cams[a], cams[b])
              for i, a in enumerate(sub) for b in sub[i + 1:]]
    if angles:
        angles = np.array(angles)
        print(f"  view_angle (deg)  : min={angles.min():.1f} "
              f"median={np.median(angles):.1f} max={angles.max():.1f}")

    n_depth = sum(1 for v in vids if cams[v]["depth_path"] is not None)
    print(f"  Views with a depth file: {n_depth}/{len(vids)}")

    checked = min(5, len(vids))
    ratios = []
    for v in vids[:checked]:
        if cams[v]["depth_path"] is None:
            continue
        d, mask = read_depth(cams[v]["depth_path"])
        ratios.append(0.0 if mask is None else float(mask.mean()))
    if ratios:
        print(f"  Depth valid ratio (first {checked} views): "
              + ", ".join(f"{r:.2f}" for r in ratios))

    pt = read_pair_txt(scene_dir / "cams" / "pair.txt")
    if pt:
        n_src = [len(v) for v in pt.values()]
        print(f"  pair.txt          : {len(pt)} reference views, "
              f"{min(n_src)}-{max(n_src)} sources each")


def main():
    ap = argparse.ArgumentParser(description="BlendedMVS I/O adapter")
    ap.add_argument("--self_test", action="store_true",
                    help="Run synthetic-fixture tests; needs no dataset.")
    ap.add_argument("--scene_dir", type=str, default=None,
                    help="Inspect a real scene (a PID folder).")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.scene_dir:
        inspect(args.scene_dir)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
