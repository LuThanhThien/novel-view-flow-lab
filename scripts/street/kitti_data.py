"""Extract a driving interval from pinned KITTI-360 sensor archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import ROOT, DEFAULT_CACHE
from prepare_pandaset import RemoteZip

PRESET = ROOT / "examples/streetnvs-kitti360-chase.json"
CAMERAS = tuple(f"image_{i:02d}" for i in range(4))


class TarPrefix(io.RawIOBase):
    """Sequential, retryable 16 MiB ranges. Stop reading after the last selected file."""

    def __init__(self, entry):
        self.entry = entry
        self.next_offset = entry.get("start_header_byte", 0)
        self.buffer = io.BytesIO()

    def read(self, size):
        data = self.buffer.read(size)
        if len(data) == size or self.next_offset == self.entry["bytes"]:
            return data
        a = self.next_offset
        b = min(self.entry["bytes"], a + 16 * 1024**2) - 1
        for attempt in range(5):
            try:
                with urlopen(
                    Request(
                        self.entry["url"] + f"?range={a}-{b}",
                        headers={"Range": f"bytes={a}-{b}"},
                    ),
                    timeout=60,
                ) as r:
                    if (
                        r.headers.get("Content-Range")
                        != f"bytes {a}-{b}/{self.entry['bytes']}"
                    ):
                        raise OSError("Unexpected TAR range")
                    block = r.read()
                if len(block) != b - a + 1:
                    raise OSError("Short TAR range")
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        self.buffer = io.BytesIO(block)
        self.next_offset = b + 1
        return data + self.read(size - len(data))


def zip_members(entry, folder, ids):
    remote = RemoteZip(url=entry["url"], size=entry["bytes"], etag=entry["etag"])
    members = {}
    suffix = ".bin" if folder.name == "velodyne_points" else ".png"
    with zipfile.ZipFile(remote) as archive:
        for frame in sorted(ids):
            name = f"{frame:010d}{suffix}"
            info = archive.getinfo(f"{entry['member_folder']}/{name}")
            dest = folder / name
            data = dest.read_bytes() if dest.exists() else b""
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                data = archive.read(info)
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(dest)
            members[str(frame)] = {
                "name": name,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    return members


def tar_members(entry, folder, ids, end):
    members = {}
    with tarfile.open(fileobj=TarPrefix(entry), mode="r|") as archive:
        for info in archive:
            f = Path(info.name)
            if not info.isfile() or not f.stem.isdigit():
                continue
            idx = int(f.stem)
            if idx > end:
                break
            if idx in ids:
                data = archive.extractfile(info).read()
                temp = folder / (f.name + ".partial")
                temp.write_bytes(data)
                temp.replace(folder / f.name)
                members[str(idx)] = {
                    "name": f.name,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                if len(members) == len(ids):
                    break
    return members


def fetch_sensor(entry, root, cfg):
    suffix = Path(entry["file"]).stem
    sensor = suffix[-8:] if "image_" in suffix else "velodyne_points"
    folder = root / "sensors" / sensor
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "source.json"
    ids = set(range(cfg["start"], cfg["end"] + 1, cfg["sensor_stride"]))
    if marker.exists():
        old = json.loads(marker.read_text())
        if old["archive"] == entry and set(map(int, old["members"])) == ids and all(
            (folder / i["name"]).is_file()
            and hashlib.sha256((folder / i["name"]).read_bytes()).hexdigest()
            == i["sha256"]
            for i in old["members"].values()
        ):
            return
    if "member_folder" in entry:
        members = zip_members(entry, folder, ids)
    else:
        members = tar_members(entry, folder, ids, cfg["end"])
    if len(members) != len(ids):
        raise ValueError(f"Incomplete {sensor} stream: {len(members)} timestamps")
    marker.write_text(
        json.dumps({"archive": entry, "members": members}, indent=2, sort_keys=True)
        + "\n"
    )
    print(f"Ready: {sensor}, {len(members)} actual sensor timestamps", flush=True)


def metadata(root, cache, seq):
    base = cache / "k360"
    base.mkdir(exist_ok=True, parents=True)
    for e in json.loads((ROOT / "kitti360-archives.lock.json").read_text()):
        if e["bytes"] > 15_000_000:
            continue
        name = e["url"].split("/")[-1]
        local = base / name
        if not local.is_file() or local.stat().st_size != e["bytes"]:
            with urlopen(
                Request(e["url"], headers={"If-Match": e["etag"]}), timeout=120
            ) as r:
                blob = r.read()
            if len(blob) != e["bytes"]:
                raise OSError(f"Incomplete {name}")
            tmp = local.with_name(name + ".partial")
            tmp.write_bytes(blob)
            tmp.replace(local)
        with zipfile.ZipFile(local) as z:
            for f in z.infolist():
                if f.is_dir() or (name != "calibration.zip" and seq not in f.filename):
                    continue
                dest = root / "metadata" / f.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(f))
    print("Ready: official calibration, trajectory and sensor timestamps", flush=True)


def acquire(cache, cfg):
    root = cache / "kitti360-chase" / cfg["sequence"]
    root.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / cfg.get("sensor_manifest", "kitti360-mirror.lock.json")
    entries = json.loads(manifest.read_text())
    if any(cfg["sequence"] not in entry["file"] for entry in entries):
        raise ValueError("Sensor manifest and experiment sequence must match")
    with ThreadPoolExecutor(max_workers=6) as ex:
        jobs = [ex.submit(fetch_sensor, e, root, cfg) for e in entries]
        jobs.append(ex.submit(metadata, root, cache, cfg["sequence"]))
        for task in jobs:
            task.result()
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--experiment", type=Path, default=PRESET)
    a = p.parse_args()
    acquire(a.cache, json.loads(a.experiment.read_text()))
