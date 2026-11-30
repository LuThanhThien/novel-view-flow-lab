"""Prepare side-offset camera poses and reproject the measured sweeps along that path."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fuse_kitti_sweeps import fuse
from kitti_data import CAMERAS, DEFAULT_CACHE
from kitti_scene import prepare
from scene import json_file


def prepare_offset(cache, preset, radius):
    cfg = json_file(preset)
    # The centered projection supplies calibrated references and measured ego poses.
    # Use its own cache name so its geometry never gets mistaken for the shifted view.
    with TemporaryDirectory() as tmp:
        centered = Path(tmp) / f"{preset.stem}-center.json"
        centered.write_bytes(preset.read_bytes())
        base = prepare(cache, centered)
    record = json_file(base / "camera.json")
    target = np.array(record["target_c2w_m"])
    x = np.clip(np.arange(len(target)) / cfg["rise_frames"], 0, 1)
    blend = x * x * (3 - 2 * x)
    # OpenCV camera coordinates point right along +X.
    target[:, :3, 3] -= target[:, :3, 0] * (cfg["left_m"] * blend[:, None])
    record["target_c2w_m"] = target.tolist()
    record["fingerprint"] = hashlib.sha256(
        record["fingerprint"].encode() + Path(__file__).read_bytes()
    ).hexdigest()
    data = base.with_name(preset.stem)
    if data.exists():
        if json_file(data / "camera.json")["fingerprint"] != record["fingerprint"]:
            raise ValueError(f"Offset input fingerprint changed at {data}")
    else:
        with TemporaryDirectory(dir=base.parent) as tmp:
            stage = Path(tmp) / "inputs"
            stage.mkdir()
            for cam in CAMERAS:
                for frame in record["sensor_ids"]:
                    ref = base / f"{cam}-{frame}.png"
                    (stage / ref.name).symlink_to(Path("..") / base.name / ref.name)
            (stage / "camera.json").write_text(json.dumps(record) + "\n")
            stage.rename(data)
    # Fusion renders fresh RGB, depth and visibility at every shifted target pose.
    return fuse(cache, preset, radius)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=2)
    args = parser.parse_args()
    prepare_offset(args.cache, args.experiment, args.radius)
