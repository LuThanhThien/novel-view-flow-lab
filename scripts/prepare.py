"""Obtain the pinned FlashRender implementation and integrity-checked model files."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from download import fetch_ranges

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/byeongjun-park/FlashRender.git"
REVISION = "fb8ac6b21a80e3d3befc9a0b664648b791e6ee75"
DEFAULT_CACHE = Path.home() / ".cache" / "novel-view-flow-lab"


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == entry["sha256"]


def prepare(cache, with_final=False):
    repo = cache / "FlashRender"
    cache.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "remote", "add", "origin", UPSTREAM], check=True
        )
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--depth=1", "origin", REVISION],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True
        )
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REVISION:
        raise RuntimeError(f"Expected upstream {REVISION}, found {head} in {repo}")
    for entry in json.loads((ROOT / "weights.lock.json").read_text()):
        if entry.get("stage") == 3 and not with_final:
            continue
        ensure_weight(cache, entry)


def ensure_weight(cache, entry):
    path = cache / "weights" / entry["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize writers for each resumable download. Independent files can run concurrently.
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if verify(path, entry):
            print(f"Verified {entry['file']}", flush=True)
            return
        partial = path.with_name(path.name + ".partial")
        # A corrupt completed partial cannot be fixed by a range request.
        if (
            partial.exists()
            and partial.stat().st_size >= entry["bytes"]
            and not verify(partial, entry)
        ):
            partial.unlink()
        if not verify(partial, entry):
            completed = partial.stat().st_size if partial.exists() else 0
            print(
                f"Fetching {entry['file']} ({(entry['bytes']-completed)/1e9:.2f} GB remaining)",
                flush=True,
            )
            fetch_ranges(entry["url"], partial, entry["bytes"])
        if not verify(partial, entry):
            raise RuntimeError(
                f"Checksum mismatch for {entry['file']}. Remove {partial} and retry."
            )
        partial.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--with-final",
        action="store_true",
        help="Also fetch the final Stage 3 checkpoint",
    )
    args = parser.parse_args()
    prepare(args.cache, args.with_final)
