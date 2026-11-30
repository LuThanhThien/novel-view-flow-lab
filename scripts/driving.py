"""Construct a moving source camera and a rising virtual camera from PandaSet poses."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from prepare_pandaset import CLIP


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_clip(cache, cfg):
    folder = cache / "data" / CLIP
    manifest = folder / "source.json"
    if not manifest.exists():
        raise FileNotFoundError(
            "Run scripts/prepare_pandaset.py to obtain the source clip."
        )
    provenance = json.loads(manifest.read_text())
    for name, expected in provenance["members_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(
                f"Input checksum mismatch for {name}. Run prepare_pandaset.py."
            )
    count = cfg["frames"]
    indices = range(cfg["first_frame"], cfg["first_frame"] + count)
    poses = json.loads((folder / "poses.json").read_text())
    intrinsics = json.loads((folder / "intrinsics.json").read_text())
    timestamps = json.loads((folder / "timestamps.json").read_text())
    w, h = cfg["width"], cfg["height"]
    frames, matrices = [], []
    with Image.open(folder / f"{indices[0]:02d}.jpg") as first:
        raw_w, raw_h = first.size
    # Use the same centered crop for the pixels and calibration. These are
    # OpenCV camera-to-world poses (+x right, +y down, +z forward).
    scale = max(w / raw_w, h / raw_h)
    crop_w, crop_h = w / scale, h / scale
    left, top = (raw_w - crop_w) / 2, (raw_h - crop_h) / 2
    box = (left, top, left + crop_w, top + crop_h)
    for i in indices:
        with Image.open(folder / f"{i:02d}.jpg") as image:
            frames.append(
                image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR, box=box)
            )
        pose = poses[i]
        quat = [pose["heading"][axis] for axis in ("x", "y", "z", "w")]
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(quat).as_matrix()
        matrix[:3, 3] = [pose["position"][axis] for axis in ("x", "y", "z")]
        matrices.append(matrix)

    source = np.linalg.inv(matrices[0]) @ np.stack(matrices)
    u = np.linspace(0, 1, count)
    rise = u * u * (3 - 2 * u)
    offset = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    offset[:, :3, :3] = Rotation.from_euler(
        "x", -cfg["pitch_down_deg"] * rise, degrees=True
    ).as_matrix()
    offset[:, 1, 3] = -cfg["rise_m"] * rise
    offset[:, 2, 3] = -cfg["pullback_m"] * rise
    target = source @ offset
    norm_k = [
        0,
        intrinsics["fx"] / crop_w,
        intrinsics["fy"] / crop_h,
        (intrinsics["cx"] - left) / crop_w,
        (intrinsics["cy"] - top) / crop_h,
        0,
        0,
    ]
    metadata = {
        "dataset": "PandaSet",
        "sequence": CLIP.as_posix(),
        "source_sha256": digest(manifest),
        "source_files": provenance,
        "source_c2w": source.tolist(),
        "source_timestamps_s": [timestamps[i] for i in indices],
        "normalized_intrinsics": norm_k[1:5],
    }
    return (
        frames,
        torch.tensor(source, dtype=torch.float32),
        torch.tensor(target, dtype=torch.float32),
        torch.tensor(norm_k, dtype=torch.float32).repeat(count, 1),
        metadata,
    )
