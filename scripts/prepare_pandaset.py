"""Fetch one calibrated front-camera clip from a pinned public PandaSet archive."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

from prepare import DEFAULT_CACHE

REVISION = "e2e123aea3b3132c67f4b395ec6120f63e190271"
ARCHIVE = f"https://huggingface.co/datasets/georghess/pandaset/resolve/{REVISION}/pandaset.zip"
ARCHIVE_SIZE = 44_520_528_731
CLIP = Path("pandaset/001/camera/front_camera")
NAMES = [f"{i:02d}.jpg" for i in range(17)] + [
    "intrinsics.json",
    "poses.json",
    "timestamps.json",
]


class RemoteZip(io.RawIOBase):
    """Seek in an immutable ZIP using HTTP Range. Read ahead through small member headers."""

    def __init__(
        self, read_ahead=384 * 1024, url=ARCHIVE, size=ARCHIVE_SIZE, etag=None
    ):
        self.url, self.size, self.etag = url, size, etag
        self.read_ahead = read_ahead
        self.position = 0
        self.cached_start = 0
        self.cached = b""

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[
            whence
        ]
        self.position = base + offset
        if self.position < 0:
            raise OSError("Seek before start of archive")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(start + size, self.size)
        if start >= stop:
            return b""
        if start < self.cached_start or stop > self.cached_start + len(self.cached):
            end = min(self.size, max(stop, start + self.read_ahead)) - 1
            req = Request(
                self.url if self.etag else f"{self.url}?range={start}-{end}",
                headers={
                    "Range": f"bytes={start}-{end}",
                    **({"If-Match": self.etag} if self.etag else {}),
                },
            )
            for attempt in range(4):
                try:
                    with urlopen(req, timeout=60) as response:
                        expected = f"bytes {start}-{end}/{self.size}"
                        if response.headers.get("Content-Range") != expected:
                            raise OSError("Unexpected archive range response")
                        data = response.read()
                    if len(data) != end - start + 1:
                        raise OSError("Incomplete archive range")
                    self.cached_start, self.cached = start, data
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        self.position = stop
        return self.cached[start - self.cached_start : stop - self.cached_start]


def prepare_clip(cache):
    folder = cache / "data" / CLIP
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(RemoteZip()) as archive:
        for name in NAMES:
            info = archive.getinfo((CLIP / name).as_posix())
            target = folder / name
            data = target.read_bytes() if target.is_file() else b""
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                data = archive.read(info)
                temp = target.with_suffix(target.suffix + ".partial")
                temp.write_bytes(data)
                temp.replace(target)
            hashes[name] = hashlib.sha256(data).hexdigest()
    (folder / "source.json").write_text(
        json.dumps(
            {"archive": ARCHIVE, "members_sha256": hashes}, indent=2, sort_keys=True
        )
        + "\n"
    )
    print(f"Ready: {folder} (17 frames, camera intrinsics, poses and timestamps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    prepare_clip(parser.parse_args().cache)
