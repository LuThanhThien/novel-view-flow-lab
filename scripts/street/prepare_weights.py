"""Obtain the StreetNVS checkpoint and the correct Wan2.2 VAE for the PandaSet transfer."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import DEFAULT_CACHE, ROOT, ensure_weight

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    cache = parser.parse_args().cache
    entries = json.loads((ROOT / "street-weights.lock.json").read_text())
    tokenizer = [
        e
        for e in json.loads((ROOT / "weights.lock.json").read_text())
        if e["file"].startswith("google/")
    ]
    for entry in tokenizer + entries:
        ensure_weight(cache, entry)
