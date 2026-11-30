"""Make StreetNVS depth, visibility, RGB and calibrated camera conditions for a continuous drive."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import yaml

from kitti_data import CAMERAS, DEFAULT_CACHE, PRESET
from scene import color_from_views, json_file, render


def transform(values):
    matrix = np.eye(4)
    matrix[:3] = np.asarray(values).reshape(3, 4)
    return matrix


def calibration_fields(path):
    fields = {}
    for line in path.read_text().splitlines():
        name, rest = line.split(":", 1)
        if name != "calib_time":
            fields[name] = np.array(rest.split(), dtype=float)
    return fields


def pinhole(width, height, hfov):
    focal = width / (2 * np.tan(np.deg2rad(hfov) / 2))
    return np.array(
        [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
    )


def rig(root, sensor_files, width, height):
    calib = root / "metadata/calibration"
    poses = {
        cam: transform(row)
        for cam, row in calibration_fields(calib / "calib_cam_to_pose.txt").items()
    }
    velo = poses["image_00"] @ np.linalg.inv(
        transform(np.loadtxt(calib / "calib_cam_to_velo.txt"))
    )
    perspective = calibration_fields(calib / "perspective.txt")
    maps, intrinsics = {}, {}
    yy, xx = np.mgrid[:height, :width]
    for cam in CAMERAS:
        tag = cam[-2:]
        with Image.open(next(iter(sensor_files[cam].values()))) as im:
            raw_size = im.size
        if cam in CAMERAS[:2]:
            original = perspective[f"P_rect_{tag}"].reshape(3, 4)[:, :3]
            rect_w, rect_h = perspective[f"S_rect_{tag}"]
            scale = max(width / rect_w, height / rect_h)
            crop = np.array(
                [
                    [scale, 0, (width - scale * rect_w) / 2],
                    [0, scale, (height - scale * rect_h) / 2],
                    [0, 0, 1],
                ]
            )
            k = crop @ original
            rotation = np.eye(4)
            rotation[:3, :3] = perspective[f"R_rect_{tag}"].reshape(3, 3)
            poses[cam] = poses[cam] @ np.linalg.inv(rotation)
            if raw_size == (int(rect_w), int(rect_h)):
                maps[cam] = ((xx - crop[0, 2]) / scale, (yy - crop[1, 2]) / scale)
            elif raw_size == tuple(perspective[f"S_{tag}"].astype(int)):
                kin = perspective[f"K_{tag}"].reshape(3, 3).copy()
                kin[2] = [0, 0, 1]
                maps[cam] = cv2.initUndistortRectifyMap(
                    kin,
                    perspective[f"D_{tag}"],
                    rotation[:3, :3],
                    k,
                    (width, height),
                    cv2.CV_32FC1,
                )
            else:
                raise ValueError(f"Unexpected {cam} image size {raw_size}")
        else:
            mei = yaml.safe_load((calib / f"{cam}.yaml").read_text().split("\n", 1)[1])
            if raw_size != (mei["image_width"], mei["image_height"]):
                raise ValueError(f"Unexpected fisheye size {raw_size}")
            k = pinhole(width, height, 105)
            x, y = (xx - k[0, 2]) / k[0, 0], (yy - k[1, 2]) / k[1, 1]
            denom = 1 + mei["mirror_parameters"]["xi"] * np.sqrt(1 + x * x + y * y)
            x, y = x / denom, y / denom
            dist, proj = mei["distortion_parameters"], mei["projection_parameters"]
            rr = x * x + y * y
            radial = 1 + dist["k1"] * rr + dist["k2"] * rr**2
            xd = x * radial + 2 * dist["p1"] * x * y + dist["p2"] * (rr + 2 * x * x)
            yd = y * radial + dist["p1"] * (rr + 2 * y * y) + 2 * dist["p2"] * x * y
            maps[cam] = (
                xd * proj["gamma1"] + proj["u0"],
                yd * proj["gamma2"] + proj["v0"],
            )
        maps[cam] = tuple(a.astype("float32") for a in maps[cam])
        intrinsics[cam] = k
    return poses, velo, intrinsics, maps


def prepare(cache, experiment):
    cfg = json_file(experiment)
    root = cache / "kitti360-chase" / cfg["sequence"]
    out = cache / "data/street-conditions" / experiment.stem
    width, height = cfg["width"], cfg["height"]
    ids = np.arange(cfg["start"], cfg["end"] + 1)
    measurements = ids[:: cfg["sensor_stride"]]
    digest = hashlib.sha256(
        experiment.read_bytes()
        + Path(__file__).read_bytes()
        + (Path(__file__).parent / "scene.py").read_bytes()
    )
    files = {}
    for sensor in (*CAMERAS, "velodyne_points"):
        folder = root / "sensors" / sensor
        source = folder / "source.json"
        digest.update(source.read_bytes())
        files[sensor] = {
            int(i): folder / v["name"] for i, v in json_file(source)["members"].items()
        }
        if set(files[sensor]) != set(measurements):
            raise ValueError(f"Incomplete {sensor}")
    metadata = root / "metadata"
    for item in sorted(f for f in metadata.rglob("*") if f.is_file()):
        digest.update(item.read_bytes())
    if out.exists():
        if json_file(out / "camera.json")["fingerprint"] == digest.hexdigest():
            return out
        raise ValueError(f"Use a fresh output cache for changed inputs: {out}")
    times_text = (
        next(p for p in metadata.rglob("timestamps.txt") if p.parent.name == "image_00")
        .read_text()
        .splitlines()
    )
    t0 = np.datetime64(times_text[ids[0]], "ns")
    times = np.array(
        [
            (np.datetime64(times_text[i], "ns") - t0) / np.timedelta64(1, "s")
            for i in ids
        ]
    )
    trajectory = np.loadtxt(next(metadata.rglob("poses.txt")))
    valid = trajectory[:, 0].astype(int)
    if valid[0] > ids[0] or valid[-1] < ids[-1] or np.any(np.diff(times) <= 0):
        raise ValueError("Requested interval lacks an ordered camera trajectory")
    # Interpolate in measured camera time only when optimized poses are missing.
    lo = max(0, np.searchsorted(valid, ids[0]) - 1)
    hi = min(len(valid), np.searchsorted(valid, ids[-1], side="right") + 1)
    pose_times = np.array(
        [
            (np.datetime64(times_text[i], "ns") - t0) / np.timedelta64(1, "s")
            for i in valid[lo:hi]
        ]
    )
    known = trajectory[lo:hi, 1:].reshape(-1, 3, 4)
    ego = np.repeat(np.eye(4)[None], len(ids), axis=0)
    ego[:, :3, :3] = Slerp(pose_times, Rotation.from_matrix(known[:, :, :3]))(
        times
    ).as_matrix()
    for i in range(3):
        ego[:, i, 3] = np.interp(times, pose_times, known[:, i, 3])
    poses, velo, intrinsics, maps = rig(root, files, width, height)
    camera0 = ego @ poses["image_00"]
    reference = np.loadtxt(next(metadata.rglob("cam0_to_world.txt")))
    actual = reference[np.isin(reference[:, 0], ids)]
    front_xyz = actual[:, 1:].reshape(-1, 4, 4)[:, :3, 3]
    error = np.linalg.norm(
        camera0[actual[:, 0].astype(int) - ids[0], :3, 3] - front_xyz, axis=1
    )
    if len(error) == 0 or error.max() > 0.02:
        raise ValueError(
            "Reconstructed front-camera poses disagree with the published trajectory"
        )
    sensor_offsets_ms = {}
    front_times = np.array(
        [times_text[i] for i in measurements], dtype="datetime64[ns]"
    )
    for clock_file in metadata.rglob("timestamps.txt"):
        sensor = clock_file.parent.name
        if sensor in files:
            ticks = clock_file.read_text().splitlines()
            other = np.array([ticks[i] for i in measurements], dtype="datetime64[ns]")
            sensor_offsets_ms[sensor] = float(
                np.max(np.abs((other - front_times) / np.timedelta64(1, "ms")))
            )

    x = np.clip(np.arange(len(ids)) / cfg["rise_frames"], 0, 1)
    blend = x * x * (3 - 2 * x)
    offsets = np.repeat(np.eye(4)[None], len(ids), axis=0)
    offsets[:, :3, :3] = Rotation.from_euler(
        "x", -cfg["pitch_down_deg"] * blend[:, None], degrees=True
    ).as_matrix()
    offsets[:, 1, 3] = -cfg["rise_m"] * blend
    offsets[:, 2, 3] = -cfg["pullback_m"] * blend
    target = camera0 @ offsets
    kt = (1 - blend[:, None, None]) * intrinsics["image_00"] + blend[
        :, None, None
    ] * pinhole(width, height, cfg["target_hfov_deg"])
    nearest = np.argmin(
        abs(times[:, None] - times[:: cfg["sensor_stride"]][None, :]), axis=1
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        colors_used = np.zeros(4, dtype=np.int64)
        reference_poses = {}
        near, far = np.inf, 0.0
        for j, frame in enumerate(measurements):
            pose = ego[frame - ids[0]]
            views = []
            for cam in CAMERAS:
                rgb = cv2.imread(str(files[cam][frame]))
                rgb = cv2.cvtColor(
                    cv2.remap(rgb, *maps[cam], cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
                )
                views.append((rgb, pose @ poses[cam], intrinsics[cam]))
                Image.fromarray(rgb).save(stage / f"{cam}-{frame}.png")
            reference_poses[str(frame)] = [v[1].tolist() for v in views]
            xyz = np.fromfile(files["velodyne_points"][frame], dtype="<f4").reshape(
                -1, 4
            )[:, :3]
            v2w = pose @ velo
            world = xyz @ v2w[:3, :3].T + v2w[:3, 3]
            colors, owner = color_from_views(world, views, width, height)
            keep = owner >= 0
            colors_used += np.bincount(owner[keep], minlength=4)
            for i in np.flatnonzero(nearest == j):
                rgb, depth = render(
                    world[keep], colors[keep], target[i], kt[i], width, height
                )
                observed = np.isfinite(depth)
                near = min(near, float(depth[observed].min()))
                far = max(far, float(depth[observed].max()))
                depth[~observed] = 0
                Image.fromarray(rgb).save(stage / f"rgb-{i}.png")
                Image.fromarray((~observed).astype("uint8") * 255).save(
                    stage / f"mask-{i}.png"
                )
                np.save(stage / f"range-{i}.npy", depth)
        if np.any(colors_used == 0):
            raise ValueError(f"Camera missing from fused geometry: {colors_used}")
        for i in range(len(ids)):
            f = stage / f"range-{i}.npy"
            depth = np.load(f)
            normalized = (np.clip((depth - near) / (far - near), 0, 1) * 255).astype(
                "uint8"
            )
            color = cv2.cvtColor(
                cv2.applyColorMap(normalized, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
            )
            color[depth == 0] = 0
            Image.fromarray(color).save(stage / f"depth-{i}.png")
            f.unlink()
        record = dict(
            fingerprint=digest.hexdigest(),
            size=[width, height],
            target_c2w_m=target.tolist(),
            target_Ks=kt.tolist(),
            reference_poses=reference_poses,
            reference_K=[intrinsics[c].tolist() for c in CAMERAS],
            source_frames=measurements[nearest].tolist(),
            sensor_ids=measurements.tolist(),
            start_timestamp=times_text[ids[0]],
            end_timestamp=times_text[ids[-1]],
            elapsed_drive_seconds=float(times[-1]),
            fps=float((len(ids) - 1) / times[-1]),
            timestamps_seconds=times.tolist(),
            depth_range_m=[near, far],
            colored_points_by_camera=dict(zip(CAMERAS, colors_used.tolist())),
            camera_path_m=float(
                np.linalg.norm(np.diff(camera0[:, :3, 3], axis=0), axis=1).sum()
            ),
            front_pose_max_translation_error_m=float(error.max()),
            max_sensor_offset_ms=sensor_offsets_ms,
            measured_ego_poses=int(np.isin(ids, valid).sum()),
        )
        (stage / "camera.json").write_text(json.dumps(record) + "\n")
        stage.rename(out)
    print(
        f"Prepared {len(ids)} target frames, {len(measurements)} multisensor times, {times[-1]:.2f} s",
        flush=True,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--experiment", type=Path, default=PRESET)
    a = p.parse_args()
    prepare(a.cache, a.experiment)
