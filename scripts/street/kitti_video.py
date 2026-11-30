"""Inspect the calibrated camera observations and sparse chase-view input before inference."""

import argparse
import json
from pathlib import Path
import tempfile

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from kitti_data import CAMERAS, DEFAULT_CACHE, PRESET


def load_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def comparison(refs, output, target_label="StreetNVS | generated chase view"):
    w, h = output.size
    canvas = Image.new("RGB", (2 * w, h + 20))
    draw = ImageDraw.Draw(canvas)
    labels = ("Front L", "Front R", "Side L", "Side R")
    for k, (im, name) in enumerate(zip(refs, labels, strict=True)):
        x, y = k % 2 * (w // 2), k // 2 * (h // 2)
        canvas.paste(im.resize((w // 2, h // 2), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle([x, y, x + 46, y + 13], fill=(18, 18, 18))
        draw.text((x + 2, y), name, fill="white")
    canvas.paste(output, (w, 0))
    draw.text((3, h + 2), "KITTI-360 | measured cameras", fill="white")
    draw.text((w + 3, h + 2), target_label, fill="white")
    return canvas


def write_conditions(cache, experiment, output):
    data = cache / "data/street-conditions" / experiment.stem
    camera = json.loads((data / "camera.json").read_text())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs.mp4"
        with imageio.get_writer(
            stage,
            fps=camera["fps"],
            codec="libx264",
            macro_block_size=1,
            ffmpeg_params=["-crf", "14", "-pix_fmt", "yuv420p"],
        ) as video:
            for i, source in enumerate(camera["source_frames"]):
                views = [load_image(data / f"{cam}-{source}.png") for cam in CAMERAS]
                target = load_image(data / f"rgb-{i}.png")
                video.append_data(
                    np.asarray(
                        comparison(
                            views, target, "Input geometry | projected LiDAR colors"
                        )
                    )
                )
        stage.rename(output)
    print(
        f"Wrote {len(camera['source_frames'])} conditioning frames to {output}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--experiment", type=Path, default=PRESET)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write_conditions(args.cache, args.experiment, args.output)
