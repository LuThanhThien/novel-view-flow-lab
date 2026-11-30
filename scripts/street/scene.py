"""Project synchronized PandaSet LiDAR and calibrated images into a rising target camera."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation

from fetch_scene import DEFAULT_CACHE, N, SENSORS

ROOT = Path(__file__).resolve().parents[2]


def json_file(path):
    return json.loads(path.read_text())


def calibration(folder, width, height):
    samples = json_file(folder / "poses.json")[:N]
    c2w = np.repeat(np.eye(4)[None], N, axis=0)
    quats = [[s["heading"][axis] for axis in ("x", "y", "z", "w")] for s in samples]
    c2w[:, :3, :3] = Rotation.from_quat(quats).as_matrix()
    c2w[:, :3, 3] = [[s["position"][axis] for axis in ("x", "y", "z")] for s in samples]
    k = json_file(folder / "intrinsics.json")
    with Image.open(folder / "00.jpg") as image:
        raw_w, raw_h = image.size
    return c2w, np.array(
        [
            [k["fx"] * width / raw_w, 0, k["cx"] * width / raw_w],
            [0, k["fy"] * height / raw_h, k["cy"] * height / raw_h],
            [0, 0, 1],
        ]
    )


def project(world, c2w, k, width, height):
    # A row-vector world point maps to camera coordinates via (point - t) @ R.
    xyz = (world - c2w[:3, 3]) @ c2w[:3, :3]
    z = xyz[:, 2]
    ids = np.flatnonzero((z > 0.5) & (z < 150))
    uv = (xyz[ids] @ k.T)[:, :2] / z[ids, None]
    x, y = np.rint(uv).astype(int).T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return ids[inside], x[inside], y[inside], z[ids[inside]]


def rgb_image(path, size):
    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))


def color_points(world, frame, root, cameras, w, h):
    views = [
        (rgb_image(root / "camera" / cam / f"{frame:02d}.jpg", (w, h)), poses[frame], k)
        for cam, (poses, k) in cameras.items()
    ]
    colors, owner = color_from_views(world, views, w, h)
    return colors, owner >= 0


def color_from_views(world, views, w, h):
    owner = np.full(len(world), -1, dtype=np.int8)
    colors = np.zeros((len(world), 3), dtype=np.uint8)
    best = np.full(len(world), -1.0, dtype=np.float32)
    for index, (rgb, pose, k) in enumerate(views):
        ids, x, y, z = project(world, pose, k, w, h)
        nearest = np.full(w * h, np.inf, dtype=np.float32)
        np.minimum.at(nearest, y * w + x, z)
        # Prefer a camera looking straight at the point. Exclude returns occluded
        # in that camera so that a foreground surface does not color a hidden point.
        cosine = z / np.linalg.norm(world[ids] - pose[:3, 3], axis=1)
        use = (z <= nearest[y * w + x] + 0.5) & (cosine > best[ids])
        colors[ids[use]] = rgb[y[use], x[use]]
        best[ids[use]] = cosine[use]
        owner[ids[use]] = index
    return colors, owner


def render(world, colors, target, k, w, h):
    ids, x, y, z = project(world, target, k, w, h)
    # Rasterize each return as a small cross, resolving visibility with a z-buffer.
    depth = np.full(w * h, np.inf, dtype=np.float32)
    rgb = np.zeros((w * h, 3), dtype=np.uint8)
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        xx, yy = x + dx, y + dy
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        pix = yy[inside] * w + xx[inside]
        zz = z[inside].astype(np.float32)
        np.minimum.at(depth, pix, zz)
        visible = zz == depth[pix]
        rgb[pix[visible]] = colors[ids[inside][visible]]
    return rgb.reshape(h, w, 3), depth.reshape(h, w)


def prepare(cache, preset):
    cfg = json_file(preset)
    n, w, h = cfg["frames"], cfg["width"], cfg["height"]
    if n != N:
        raise ValueError("The prepared PandaSet clip contains 49 frames.")
    root = cache / "data/pandaset" / cfg["sequence"]
    source = json_file(root / "street-source.json")
    # PandaSet publishes its LiDAR as pandas pickles. Only deserialize the archive
    # members checked by fetch_scene.py and identified in the pinned manifest.
    cameras = {cam: calibration(root / "camera" / cam, w, h) for cam in SENSORS}
    front, k = cameras["front_camera"]
    fraction = np.clip(np.linspace(0, 1, n) / 0.8, 0, 1)
    rise = fraction**2 * (3 - 2 * fraction)
    offset = np.repeat(np.eye(4)[None], n, axis=0)
    offset[:, :3, :3] = Rotation.from_euler(
        "x", (-cfg["pitch_down_deg"] * rise)[:, None], degrees=True
    ).as_matrix()
    offset[:, 1, 3] = -cfg["rise_m"] * rise
    offset[:, 2, 3] = -cfg["pullback_m"] * rise
    target = front @ offset
    out = cache / "data" / "street-conditions" / preset.stem
    out.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(
        preset.read_bytes()
        + (root / "street-source.json").read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()
    if out.is_dir() and json_file(out / "camera.json")["fingerprint"] == fingerprint:
        return out
    if out.exists():
        raise FileExistsError(
            f"Cached conditions differ; use a new cache or preset name: {out}"
        )
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        depths = []
        for i in range(n):
            name = f"lidar/{i:02d}.pkl.gz"
            cloud_path = root / name
            if (
                hashlib.sha256(cloud_path.read_bytes()).hexdigest()
                != source["members_sha256"][name]
            ):
                raise ValueError(f"Source checksum mismatch: {name}")
            points = pd.read_pickle(cloud_path)[["x", "y", "z"]].to_numpy(
                dtype=np.float64
            )
            colors, keep = color_points(points, i, root, cameras, w, h)
            rgb, depth = render(points[keep], colors[keep], target[i], k, w, h)
            mask = ~np.isfinite(depth)
            depth[mask] = 0
            Image.fromarray(rgb).save(stage / f"rgb-{i:02d}.png")
            Image.fromarray(mask.astype("uint8") * 255).save(
                stage / f"mask-{i:02d}.png"
            )
            depths.append(depth)
        depths = np.stack(depths)
        near, far = float(depths[depths > 0].min()), float(depths.max())
        for i, depth in enumerate(depths):
            v = (np.clip((depth - near) / (far - near), 0, 1) * 255).astype("uint8")
            colors = cv2.cvtColor(
                cv2.applyColorMap(v, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
            )
            colors[depth == 0] = 0
            Image.fromarray(colors).save(stage / f"depth-{i:02d}.png")
        record = {
            "fingerprint": fingerprint,
            "source_manifest_sha256": hashlib.sha256(
                (root / "street-source.json").read_bytes()
            ).hexdigest(),
            "size": [w, h],
            "target_c2w_m": target.tolist(),
            "target_K": k.tolist(),
            "reference_c2w_m": [cameras[c][0][0].tolist() for c in SENSORS],
            "reference_K": [cameras[c][1].tolist() for c in SENSORS],
            "depth_range_m": [near, far],
        }
        (stage / "camera.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(out)
    print(f"Wrote {n} synchronized RGB/mask/depth inputs to {out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "examples/streetnvs-pandaset.json"
    )
    args = parser.parse_args()
    prepare(args.cache, args.experiment)
