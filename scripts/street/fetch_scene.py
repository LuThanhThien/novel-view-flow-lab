"""Fetch synchronized photos and LiDAR for a 49-frame StreetNVS transfer run."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import DEFAULT_CACHE
from prepare_pandaset import ARCHIVE, RemoteZip

SENSORS = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "left_camera",
    "right_camera",
)
N = 49


def fetch(cache):
    root = cache / "data/pandaset/001"
    files = [f"lidar/{i:02d}.pkl.gz" for i in range(N)]
    for cam in SENSORS:
        folder = f"camera/{cam}/"
        files.extend(folder + f"{i:02d}.jpg" for i in range(N))
        files.extend(
            folder + name
            for name in ("poses.json", "intrinsics.json", "timestamps.json")
        )
    hashes = {}
    with zipfile.ZipFile(RemoteZip(read_ahead=5 * 1024**2)) as archive:
        entries = [(name, archive.getinfo("pandaset/001/" + name)) for name in files]
        for i, (name, info) in enumerate(
            sorted(entries, key=lambda entry: entry[1].header_offset)
        ):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = target.read_bytes() if target.is_file() else b""
            if len(blob) != info.file_size or zlib.crc32(blob) != info.CRC:
                blob = archive.read(info)
                tmp = target.with_name(target.name + ".partial")
                tmp.write_bytes(blob)
                tmp.replace(target)
            hashes[name] = hashlib.sha256(blob).hexdigest()
            if (i + 1) % 50 == 0:
                print(f"Verified {i + 1}/{len(entries)} sensor files", flush=True)
    (root / "street-source.json").write_text(
        json.dumps(
            {"archive": ARCHIVE, "members_sha256": hashes}, indent=2, sort_keys=True
        )
        + "\n"
    )
    print(f"Ready: {len(hashes)} sensor files in {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    fetch(parser.parse_args().cache)
