"""Run KwaiVGI's released ReCamMaster-Wan2.1 weights at their native spatial resolution."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from accelerate import init_empty_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import DEFAULT_CACHE, ROOT
from infer import write_outputs
from streaming import DTYPE, encode_tokens, mapped, page_block, release

REV = "fcf98bc86e876bb534518cd99e8a65b282f0f16e"


def camera_emb(upstream, cfg):
    data = json.loads(
        (upstream / "example_test_data/cameras/camera_extrinsics.json").read_text()
    )
    n = (cfg["frames"] - 1) // 4 + 1
    indices = np.rint(np.linspace(0, cfg["trajectory_end_frame"], n)).astype(int)
    out = []
    for i in indices:
        raw = data[f"frame{i}"][f"cam{cfg['camera']:02d}"]
        matrix = (
            np.fromstring(raw.replace("[", " ").replace("]", " "), sep=" ")
            .reshape(4, 4)
            .T
        )
        c2w = matrix[:, [1, 2, 0, 3]].copy()
        c2w[:3, 1] *= -1
        c2w[:3, 3] /= 100
        out.append(c2w)
    normalized = np.linalg.inv(out[0]) @ np.stack(out)
    return (
        torch.tensor(normalized[:, :3].reshape(1, n, 12), dtype=DTYPE, device="cuda"),
        normalized.tolist(),
    )


def run(args):
    from diffsynth.models.wan_video_dit import WanModel
    from diffsynth.models.wan_video_text_encoder import WanTextEncoder
    from diffsynth.models.wan_video_vae import WanVideoVAE
    from diffsynth.prompters.wan_prompter import HuggingfaceTokenizer
    from diffsynth.pipelines.wan_video_recammaster import model_fn_wan_video
    from diffsynth.schedulers.flow_match import FlowMatchScheduler

    cfg = json.loads(args.experiment.read_text())
    n, w, h, steps = cfg["frames"], cfg["width"], cfg["height"], cfg["steps"]
    if (h, w) != (480, 832) or n % 4 != 1:
        raise ValueError(
            "The released camera embedding expects 832 × 480 and 4k+1 frames"
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weights = args.cache / "weights"
    ckpt = weights / "recammaster/step20000.ckpt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    imgpath = args.experiment.parent / cfg["image"]
    with Image.open(imgpath) as image:
        source = ImageOps.fit(
            image.convert("RGB"), (w, h), method=Image.Resampling.BILINEAR
        )
    camera, poses = camera_emb(args.cache / "ReCamMaster", cfg)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    prompts = [cfg["caption"], cfg["negative_prompt"]]
    tok = HuggingfaceTokenizer(
        str(weights / "google/umt5-xxl"), seq_len=512, clean="whitespace"
    )
    ids, mask = tok(prompts, return_mask=True, add_special_tokens=True)
    print("Encoding the positive and negative ReCamMaster prompts", flush=True)
    ctx = encode_tokens(weights, ids, mask, WanTextEncoder)
    release()

    def vae():
        with init_empty_weights():
            result = WanVideoVAE()
        state = result.state_dict_converter().from_civitai(
            mapped(weights / "Wan2.1_VAE.pth")
        )
        result.load_state_dict(state, assign=True, strict=True)
        return result.eval().to(device="cuda", dtype=DTYPE)

    pixels = (
        torch.from_numpy(np.array(source)).permute(2, 0, 1).float().div(127.5).sub(1)
    )
    video = pixels[None, :, None].repeat(1, 1, n, 1, 1).to(device="cuda", dtype=DTYPE)
    print("Encoding the source with the released Wan VAE", flush=True)
    model = vae()
    tiled = dict(device="cuda", tiled=True, tile_size=(30, 34), tile_stride=(18, 22))
    z = model.encode(video, **tiled).to(device="cuda", dtype=DTYPE)
    del model, video
    release()
    with init_empty_weights():
        model = WanModel(
            dim=1536,
            in_dim=16,
            ffn_dim=8960,
            out_dim=16,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=12,
            num_layers=30,
            has_image_input=False,
        )
        for block in model.blocks:
            block.cam_encoder = torch.nn.Linear(12, 1536)
            block.projector = torch.nn.Linear(1536, 1536)
    model.load_state_dict(mapped(ckpt), strict=True, assign=True)
    model.eval()
    for name, child in model.named_children():
        if name != "blocks":
            child.to(device="cuda", dtype=DTYPE)
    for i, block in enumerate(model.blocks):
        if i < args.resident_blocks:
            block.to(device="cuda", dtype=DTYPE)
        else:
            page_block(block)
    scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
    scheduler.set_timesteps(steps, denoising_strength=1.0, shift=5.0)
    generator = torch.Generator("cpu").manual_seed(cfg["seed"])
    x = torch.randn(z.shape, generator=generator).to(device="cuda", dtype=DTYPE)
    for i, t in enumerate(scheduler.timesteps):
        ts = t[None].to(device="cuda", dtype=DTYPE)
        joint = torch.cat([x, z], dim=2)
        print(f"ReCamMaster rectified-flow step {i+1}/{steps}", flush=True)
        a = model_fn_wan_video(model, joint, ts, camera, ctx[:1])
        b = model_fn_wan_video(model, joint, ts, camera, ctx[1:])
        pred = b + cfg["guidance"] * (a - b)
        x = scheduler.step(pred[:, :, : x.shape[2]], t, x)
    del model, block, child, joint, z, pred, a, b, ctx
    release()
    print("Decoding the ReCamMaster target view", flush=True)
    decoded = vae().decode(x, **tiled)
    if not torch.isfinite(decoded).all():
        raise ValueError("Non-finite decoder output")
    rgb = (
        decoded[0]
        .permute(1, 2, 3, 0)
        .float()
        .add(1)
        .mul(127.5)
        .clamp(0, 255)
        .byte()
        .cpu()
        .numpy()
    )
    frames = [Image.fromarray(f) for f in rgb]
    if len(frames) != n:
        raise ValueError("Incomplete decoded output")
    elapsed = time.perf_counter() - start
    record = dict(
        experiment=cfg,
        upstream_revision=REV,
        source_sha256=hashlib.sha256(imgpath.read_bytes()).hexdigest(),
        weights=json.loads((ROOT / "recam-weights.lock.json").read_text()),
        camera_c2w_latent_frames=poses,
        decoded_frames=n,
        model_calls=2 * steps,
        resident_blocks=args.resident_blocks,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        peak_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        seconds_including_model_loads=round(elapsed, 2),
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        write_outputs(
            stage,
            [source] * n,
            frames,
            cfg["fps"],
            "Input | fixed camera",
            "ReCamMaster | target camera",
            preview_width=384,
        )
        record["artifact_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in stage.iterdir()
        }
        (stage / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(args.output)
    print(f"Wrote {n} frames to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "examples/recam-coffee.json"
    )
    parser.add_argument("--resident-blocks", type=int, choices=range(31), default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.cache / "ReCamMaster"
    head = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REV:
        raise ValueError(f"Expected ReCamMaster revision {REV}")
    sys.path.insert(0, str(upstream))
    with torch.inference_mode():
        run(args)
