"""Generate a camera-controlled retake from a photograph or driving clip using FlashRender."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import tempfile

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from prepare import DEFAULT_CACHE, REVISION, ROOT


def log(message):
    print(message, flush=True)


def photo_cameras(cfg):
    n, w, h = cfg["frames"], cfg["width"], cfg["height"]
    source = torch.eye(4).repeat(n, 1, 1)
    target = source.clone()
    for i, fraction in enumerate(torch.linspace(0, 1, n).tolist()):
        a = math.radians(cfg["yaw_deg"]) * fraction
        b = -math.radians(cfg["elevation_deg"]) * fraction
        yaw = torch.tensor(
            [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
        )
        pitch = torch.tensor(
            [[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]
        )
        rotation = yaw @ pitch
        radius = cfg["orbit_radius"]
        target[i, :3, :3] = rotation
        target[i, :3, 3] = torch.tensor([0.0, 0.0, radius]) - radius * rotation[:, 2]
    focal = w / (2 * math.tan(math.radians(cfg["horizontal_fov_deg"]) / 2))
    intrinsics = torch.tensor([0, focal / w, focal / h, 0.5, 0.5, 0, 0]).repeat(n, 1)

    return source, target, intrinsics


def camera_inputs(source, target, intrinsics):
    n = len(source)

    def packed(pose):
        return (
            torch.cat([intrinsics, pose[:, :3].reshape(n, 12)], dim=1)
            .unsqueeze(0)
            .cuda()
        )

    return (
        packed(source),
        packed(target),
        (torch.linalg.inv(source) @ target)[:, :3].reshape(1, n, 12).cuda(),
    )


def paired_frame(left, right, source_label, model_label):
    w, h = left.size
    canvas = Image.new("RGB", (2 * w, h + 24), "#172834")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), source_label, fill="white")
    draw.text((w + 8, 5), model_label, fill="white")
    canvas.paste(left, (0, 24))
    canvas.paste(right, (w, 24))
    return canvas


def write_outputs(
    folder,
    sources,
    frames,
    fps,
    source_label,
    model_label="FlashRender | target camera",
    preview_stride=1,
    preview_width=None,
):
    with imageio.get_writer(
        folder / "generated.mp4",
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=["-crf", "14", "-pix_fmt", "yuv420p"],
    ) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    pairs = []
    for i, (source, frame) in enumerate(zip(sources, frames, strict=True)):
        if i % preview_stride:
            continue
        if preview_width:
            size = (preview_width, round(frame.height * preview_width / frame.width))
            source, frame = (
                im.resize(size, Image.Resampling.LANCZOS) for im in (source, frame)
            )
        pairs.append(paired_frame(source, frame, source_label, model_label))
    pairs[0].save(
        folder / "preview.gif",
        save_all=True,
        append_images=pairs[1:],
        duration=round(1000 * preview_stride / fps),
        loop=0,
        optimize=True,
    )
    frames[-1].save(folder / "last-frame.png")


def run(args):
    from diffsynth.pipelines.wan_video_new import (
        WanVideoPipeline,
        WanVideoUnit_FunCameraControl,
        WanVideoUnit_FunCamera_V2V,
        model_fn_wan_video,
    )
    from models import DTYPE, image_features, load_dit, load_vae, release, text_features
    from types import SimpleNamespace

    cfg = json.loads(args.experiment.read_text())
    n, h, w = cfg["frames"], cfg["height"], cfg["width"]
    if n < 5 or n % 4 != 1 or w % 16 or h % 16 or cfg["steps"] != 4:
        raise ValueError(
            "Use 4k+1 frames, sides divisible by 16, and four model calls."
        )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This preset requires a BF16-capable CUDA GPU.")
    checkpoints = {
        2: "meanflow_epoch_20.safetensors",
        3: "onpolicy_epoch_5.safetensors",
    }
    stage = cfg.get("stage", 2)
    checkpoint = checkpoints[stage]
    weights = args.cache / "weights"
    if not (weights / checkpoint).is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint}. Run prepare.py --with-final for Stage 3."
        )
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    if cfg.get("dataset") == "pandaset-001-front":
        from driving import read_clip

        sources, source_pose, target_pose, intrinsics, source_meta = read_clip(
            args.cache, cfg
        )
        source_label = "PandaSet | recorded front camera"
    elif "image" in cfg:
        input_path = args.experiment.parent / cfg["image"]
        with Image.open(input_path) as original:
            img = ImageOps.fit(
                original.convert("RGB"), (w, h), method=Image.Resampling.BILINEAR
            )
        sources = [img] * n
        source_pose, target_pose, intrinsics = photo_cameras(cfg)
        source_meta = {
            "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()
        }
        source_label = "Input | fixed camera"
    else:
        raise ValueError("Specify a supported dataset or an image in the preset")
    video = torch.from_numpy(np.stack([np.asarray(image) for image in sources]))
    video = (
        video.permute(3, 0, 1, 2).unsqueeze(0).float().div(127.5).sub(1).contiguous()
    )
    src, dst, relative = camera_inputs(source_pose, target_pose, intrinsics)
    pipe = WanVideoPipeline(device="cuda", torch_dtype=DTYPE)
    torch.cuda.reset_peak_memory_stats()
    log("Encode the supplied caption with UMT5 on CUDA, one block at a time.")
    t0 = time.perf_counter()
    context = text_features(weights, cfg["caption"])
    release()
    log("Encode the real source image with CLIP on CUDA.")
    clip = image_features(weights, video[:, :, 0])
    release()
    log("Encode the source clip with the Wan VAE on CUDA.")
    vae = load_vae(weights)
    encoded = vae.encode(video.to(DTYPE), device="cuda").to(device="cuda", dtype=DTYPE)
    del vae
    release()
    log(f"Merge the camera-control base and Stage {stage} weights.")
    model = load_dit(weights, args.resident_blocks, checkpoint)
    # Both official camera units can produce their conditioning without the VAE.
    camera_pipe = SimpleNamespace(dit=model, vae=None, device="cuda", torch_dtype=DTYPE)
    control = WanVideoUnit_FunCameraControl().process(
        camera_pipe, h, w, n, dst, None, False, None, None
    )
    control.update(
        WanVideoUnit_FunCamera_V2V().process(camera_pipe, h, w, n, src, relative)
    )
    latent = pipe.generate_noise(encoded.shape, seed=cfg["seed"], rand_device="cpu")
    pipe.scheduler.set_timesteps(cfg["steps"], denoising_strength=1, shift=5)
    for i, t in enumerate(pipe.scheduler.timesteps):
        r = (
            pipe.scheduler.timesteps[i + 1]
            if i + 1 < cfg["steps"]
            else torch.zeros_like(t)
        )
        log(f"MeanFlow call {i+1}/{cfg['steps']} on {torch.cuda.get_device_name()}.")
        with torch.autocast("cuda", dtype=DTYPE):
            velocity, _ = model_fn_wan_video(
                model,
                latents=latent,
                timestep=t[None].cuda(),
                timestep_r=r[None].cuda(),
                context=context,
                clip_feature=clip,
                y=encoded,
                **control,
            )
        latent = pipe.scheduler.step(velocity, t, latent)
    del model, camera_pipe, control, clip, context, encoded, velocity
    release()
    log("Decode generated target-view latents on CUDA.")
    vae = load_vae(weights)
    decoded = vae.decode(latent, device="cuda")
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite decoded values")
    frames = pipe.vae_output_to_video(decoded)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    record = dict(
        experiment=cfg,
        checkpoint=checkpoint,
        **source_meta,
        flashrender_revision=REVISION,
        target_c2w=target_pose.tolist(),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        compute_capability=list(torch.cuda.get_device_capability()),
        device_memory_mib=round(
            torch.cuda.get_device_properties(0).total_memory / 2**20
        ),
        weight_manifest_sha256=hashlib.sha256(
            (ROOT / "weights.lock.json").read_bytes()
        ).hexdigest(),
        python=platform.python_version(),
        resident_blocks=args.resident_blocks,
        model_calls=cfg["steps"],
        seconds_including_model_loads=round(seconds, 2),
        peak_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        decoded_frames=len(frames),
        local_video="generated.mp4",
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        finished = Path(staging) / "complete"
        finished.mkdir()
        write_outputs(finished, sources, frames, cfg["fps"], source_label)
        for filename in ("generated.mp4", "preview.gif", "last-frame.png"):
            with (finished / filename).open("rb") as artifact:
                record.setdefault("artifact_sha256", {})[filename] = (
                    hashlib.file_digest(artifact, "sha256").hexdigest()
                )
        (finished / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        finished.rename(out)
    log(f"Wrote {len(frames)} generated frames to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "examples/coffee-orbit.json"
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resident-blocks", type=int, choices=range(31), default=10, metavar="0-30"
    )
    args = parser.parse_args()
    upstream = args.cache / "FlashRender"
    got = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if got != REVISION:
        raise RuntimeError("Run prepare.py with the pinned upstream checkout.")
    sys.path.insert(0, str(upstream))
    with torch.inference_mode():
        run(args)
