"""Resume large immutable Hugging Face downloads using verified HTTP byte ranges."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

CHUNK = 32 * 1024**2


def fetch_ranges(url, path: Path, total, workers=6):
    start = path.stat().st_size if path.exists() else 0
    ranges = [(a, min(total, a + CHUNK) - 1) for a in range(start, total, CHUNK)]
    parts = path.with_name(path.name + ".ranges")
    parts.mkdir(exist_ok=True)

    def fetch(bounds):
        a, b = bounds
        fragment = parts / f"{a}-{b}"
        expected = b - a + 1
        if fragment.exists() and fragment.stat().st_size == expected:
            return fragment
        for attempt in range(6):
            try:
                req = Request(
                    url + f"?range={a}-{b}", headers={"Range": f"bytes={a}-{b}"}
                )
                with urlopen(req, timeout=90) as response:
                    if not (response.status == 200 and a == 0 and b == total - 1):
                        if (
                            response.headers.get("Content-Range")
                            != f"bytes {a}-{b}/{total}"
                        ):
                            raise OSError(
                                f"Unexpected HTTP range for {path.name} at {a}"
                            )
                    with fragment.open("wb") as target:
                        shutil.copyfileobj(response, target, length=1024**2)
                if fragment.stat().st_size != expected:
                    raise OSError("Incomplete range")
                return fragment
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt, 15))

    with ThreadPoolExecutor(max_workers=workers) as pool, path.open("ab") as combined:
        for frag in pool.map(fetch, ranges):
            with frag.open("rb") as source:
                shutil.copyfileobj(source, combined, length=1024**2)
            combined.flush()
            frag.unlink()
    if not any(parts.iterdir()):
        parts.rmdir()
