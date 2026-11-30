"""Fetch one of the additional general novel-view models and its pinned dependencies."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import DEFAULT_CACHE, ROOT, ensure_weight

REV = "fcf98bc86e876bb534518cd99e8a65b282f0f16e"


def prepare(model, cache):
    cache.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / f"{model}-weights.lock.json").read_text())
    if model == "recam":
        repo = cache / "ReCamMaster"
        if not repo.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    "https://github.com/KwaiVGI/ReCamMaster.git",
                    str(repo),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "sparse-checkout",
                    "set",
                    "diffsynth",
                    "example_test_data/cameras",
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--detach", REV], check=True
            )
        rev = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if rev != REV:
            raise RuntimeError(f"Expected upstream commit {REV} in {repo}")
        base = json.loads((ROOT / "weights.lock.json").read_text())
        entries.extend(
            e
            for e in base
            if e["file"].startswith("google/")
            or e["file"] in ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth")
        )
    for entry in entries:
        ensure_weight(cache, entry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("recam", "zero"))
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = p.parse_args()
    prepare(args.model, args.cache)
