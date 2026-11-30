"""Check a completed local run's hashes and decode its full MP4s."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg


def check(folder):
    run = json.loads((folder / "run.json").read_text())
    cfg = run["experiment"]
    count = run.get("decoded_frames", run.get("views", cfg.get("frames")))
    width, height = cfg["width"], cfg["height"]
    if "views" in run:  # Zero123++ writes tiles from a 2-column, 3-row output grid.
        width, height = width // 2, height // 3
    for name, expected_hash in run["artifact_sha256"].items():
        file = folder / name
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Checksum mismatch: {file}")
        if file.suffix != ".mp4":
            continue
        reader = imageio_ffmpeg.read_frames(str(file))
        try:
            metadata = next(reader)
            actual = sum(1 for _ in reader)
        finally:
            reader.close()
        if actual != count:
            raise ValueError(f"{file}: expected {count} decoded frames, got {actual}")
        if name == "generated.mp4" and metadata["size"] != (width, height):
            raise ValueError(f"{file}: unexpected video dimensions {metadata['size']}")
        print(
            f"{file}: {actual} frames, {metadata['size'][0]} × {metadata['size'][1]}, {metadata['fps']:.2f} FPS",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        check(folder)
