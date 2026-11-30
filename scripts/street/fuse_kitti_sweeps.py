"""Fill holes in the target geometry using adjacent, world-aligned measured LiDAR sweeps."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from kitti_data import CAMERAS, DEFAULT_CACHE, PRESET
from kitti_scene import calibration_fields, transform
from scene import color_from_views, json_file, render


def fuse(cache, preset, radius):
    if radius < 1:
        raise ValueError("The fusion radius must be positive")
    cfg = json_file(preset)
    root = cache / "kitti360-chase" / cfg["sequence"]
    data = cache / "data/street-conditions" / preset.stem
    record = json_file(data / "camera.json")
    out = data.with_name(f"{data.name}-sweeps{radius}")
    signature = hashlib.sha256(
        record["fingerprint"].encode()
        + str(radius).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()
    if out.exists():
        if json_file(out / "camera.json")["fingerprint"] == signature:
            return out
        raise FileExistsError(f"Geometry or code changed, choose another cache: {out}")
    ids = record["sensor_ids"]
    all_times = np.asarray(record["timestamps_seconds"])
    sensor_times = all_times[np.asarray(ids) - cfg["start"]]
    width, height = record["size"]
    calib = root / "metadata/calibration"
    rect = np.eye(4)
    rect[:3, :3] = calibration_fields(calib / "perspective.txt")["R_rect_00"].reshape(
        3, 3
    )
    velo_to_rect = rect @ np.linalg.inv(
        transform(np.loadtxt(calib / "calib_cam_to_velo.txt"))
    )
    ks = np.asarray(record["reference_K"])

    @lru_cache(maxsize=2 * radius + 1)
    def color_sweep(j):
        frame = ids[j]
        poses = np.asarray(record["reference_poses"][str(frame)])
        views = []
        for cam, pose, k in zip(CAMERAS, poses, ks, strict=True):
            with Image.open(data / f"{cam}-{frame}.png") as im:
                views.append((np.array(im.convert("RGB")), pose, k))
        xyz = np.fromfile(
            root / "sensors/velodyne_points" / f"{frame:010d}.bin", dtype="<f4"
        ).reshape(-1, 4)[:, :3]
        to_world = poses[0] @ velo_to_rect
        world = xyz @ to_world[:3, :3].T + to_world[:3, 3]
        colors, owner = color_from_views(world, views, width, height)
        return world[owner >= 0], colors[owner >= 0]

    seen_before = seen_after = 0
    near, far = np.inf, 0.0
    with tempfile.TemporaryDirectory(dir=data.parent) as tmp:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        for cam in CAMERAS:
            for f in data.glob(f"{cam}-*.png"):
                (stage / f.name).symlink_to(Path("..") / data.name / f.name)
        for i, frame in enumerate(record["source_frames"]):
            center = ids.index(frame)
            candidates = range(
                max(0, center - radius), min(len(ids), center + radius + 1)
            )
            order = sorted(
                candidates,
                key=lambda j: (j != center, abs(sensor_times[j] - all_times[i])),
            )
            target, k = (
                np.asarray(record["target_c2w_m"][i]),
                np.asarray(record["target_Ks"][i]),
            )
            rgb, depth = render(*color_sweep(center), target, k, width, height)
            seen_before += int(np.isfinite(depth).sum())
            for j in order[1:]:
                extra, z = render(*color_sweep(j), target, k, width, height)
                fill = ~np.isfinite(depth) & np.isfinite(z)
                depth[fill] = z[fill]
                rgb[fill] = extra[fill]
            seen = np.isfinite(depth)
            seen_after += int(seen.sum())
            near = min(near, float(depth[seen].min()))
            far = max(far, float(depth[seen].max()))
            depth[~seen] = 0
            np.save(stage / f"range-{i}.npy", depth)
            Image.fromarray(rgb).save(stage / f"rgb-{i}.png")
            Image.fromarray((~seen).astype("uint8") * 255).save(stage / f"mask-{i}.png")
        for i in range(len(all_times)):
            f = stage / f"range-{i}.npy"
            depth = np.load(f)
            scalar = (np.clip((depth - near) / (far - near), 0, 1) * 255).astype(
                "uint8"
            )
            colors = cv2.cvtColor(
                cv2.applyColorMap(scalar, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
            )
            colors[depth == 0] = 0
            Image.fromarray(colors).save(stage / f"depth-{i}.png")
            f.unlink()
        pixels = len(all_times) * width * height
        record.update(
            fingerprint=signature,
            depth_range_m=[near, far],
            geometry_fusion=dict(
                radius_sweeps=radius,
                source="nearest sweep first, fill remaining unseen pixels from neighbors in timestamp order",
                mean_observed_fraction_single_sweep=seen_before / pixels,
                mean_observed_fraction_fused=seen_after / pixels,
                maximum_neighbor_offset_seconds=float(
                    max(
                        sensor_times[min(len(ids) - 1, j + radius)] - sensor_times[j]
                        for j in range(len(ids))
                    )
                ),
            ),
        )
        (stage / "camera.json").write_text(json.dumps(record) + "\n")
        stage.rename(out)
    print(
        f"Measured geometry covers {seen_before / pixels:.1%} before and {seen_after / pixels:.1%} after neighboring sweeps",
        flush=True,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--experiment", type=Path, default=PRESET)
    p.add_argument("--radius", type=int, default=2)
    a = p.parse_args()
    fuse(a.cache, a.experiment, a.radius)
