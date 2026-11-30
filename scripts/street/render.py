"""Render a virtual chase camera with the released StreetNVS weights on PandaSet."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time
from importlib.metadata import version

from accelerate import init_empty_weights
from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open
from PIL import Image
import torch

from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from diffsynth.models.wan_video_vae import WanVideoVAE38, WanVideoVAEStateDictConverter
from streetnvs.camera import prepare_camera_dit_input
from streetnvs.model import StreetNVSModel
from streetnvs.pipeline import StreetNVSPipeline, model_fn_wan_video
from streetnvs.pipeline_units import (
    StreetNVSUnit_ImageEmbedderFused,
    StreetNVSUnit_ReferenceLatents,
    StreetNVSUnit_COND,
)
from block_reader import BlockReader
from scene import DEFAULT_CACHE, ROOT, SENSORS, json_file, rgb_image
from streaming import DTYPE, encode_tokens, mapped, release
from infer import write_outputs


def view_calibration(record, w, h):
    target = torch.tensor(record["target_c2w_m"], dtype=torch.float64)
    reference = torch.tensor(record["reference_c2w_m"], dtype=torch.float64)
    # Match streetnvs.data.load_sample: source poses are in metres; translations
    # in the camera attention stream use a 0.1 scale and the first target origin.
    target[:, :3, 3] *= 0.1
    reference[:, :3, 3] *= 0.1
    anchor = torch.linalg.inv(target[0])

    def normalize(ks):
        out = torch.eye(4).repeat(len(ks), 1, 1)
        out[:, :3, :3] = torch.as_tensor(ks, dtype=torch.float32)
        out[:, 0, :] /= w
        out[:, 1, :] /= h
        return out

    return (
        torch.linalg.inv(anchor @ target).float(),
        normalize(
            record["target_Ks"]
            if "target_Ks" in record
            else [record["target_K"]] * len(target)
        ),
        torch.linalg.inv(anchor @ reference).float(),
        normalize(record["reference_K"]),
    )


def camera_tokens(cams, n, w, h, rows, cols, device, dtype):
    """Evaluate the published ray encoder with the true intrinsics of each view."""
    targets, target_k, references, reference_k = cams
    target_indices = [0] + [1 + 4 * i for i in range((n - 1) // 4)]
    # Reference time IDs follow the authors' convention. The denoiser separately
    # offsets their RoPE positions. Target poses use the original VAE time stride.
    poses = torch.cat([references, targets[target_indices]])
    matrices = torch.cat([reference_k, target_k[target_indices]])
    time_ids = [0] * len(references) + list(range(len(target_indices)))
    entries = []
    for i, tid in enumerate(time_ids):
        entry = prepare_camera_dit_input(
            poses[i : i + 1],
            matrices[i : i + 1],
            height=h,
            width=w,
            patches_y=rows,
            patches_x=cols,
            device=device,
            dtype=dtype,
            frame_ids=torch.tensor([tid], dtype=torch.long),
            is_video=False,
        )
        entries.append(entry)
    return {
        key: torch.cat(
            [entry[key] for entry in entries], dim=0 if key == "frame_ids" else 1
        )
        for key in ("viewmats", "cam_emb", "frame_ids")
    }


def vae_model(weights):
    with init_empty_weights():
        model = WanVideoVAE38()
    state = WanVideoVAEStateDictConverter().from_civitai(
        mapped(weights / "Wan2.2_VAE.pth")
    )
    model.load_state_dict(state, assign=True, strict=True)
    del state
    return model.eval().to(device="cuda", dtype=DTYPE)


def load_denoiser(checkpoint, h, w, resident, reader=None):
    with init_empty_weights():
        model = StreetNVSModel(h, w)
        model = inject_adapter_in_model(
            LoraConfig(r=1024, lora_alpha=1024, target_modules=["ffn.0", "ffn.2"]),
            model,
        )
    model.eval()
    expected = set(model.state_dict())
    if (
        set(checkpoint.keys()) != expected
        or checkpoint.metadata().get("streetnvs_format") != "2"
    ):
        raise ValueError("Checkpoint and released StreetNVS architecture do not match")

    def load_part(part, prefix):
        state = {
            name: checkpoint.get_tensor(prefix + "." + name)
            for name in part.state_dict()
        }
        part.load_state_dict(state, strict=True, assign=True)
        part.to(device="cuda", dtype=DTYPE)

    def before(prefix):
        def load(module, inputs):
            load_part(module, prefix)

        return load

    def after(module, inputs, output):
        module.to_empty(device="meta")

    for name, part in model.named_children():
        if name != "geo_dit_blocks":
            load_part(part, name)
    for i, block in enumerate(model.geo_dit_blocks):
        prefix = f"geo_dit_blocks.{i}"
        if i < resident:
            load_part(block, prefix)
        elif reader is not None:
            reader.attach(block, i)
        else:
            block.register_forward_pre_hook(before(prefix))
            block.register_forward_hook(after)
    return model


def condition(pipe, cfg, images, conditions, weights, target_anchor=None):
    n, w, h = cfg["frames"], cfg["width"], cfg["height"]
    pipe.vae = vae_model(weights)
    options = dict(
        height=h, width=w, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    )
    noise = pipe.generate_noise(
        (1, 48, (n - 1) // 4 + 1, h // 16, w // 16),
        seed=cfg["seed"],
        rand_device="cuda",
    )
    fused = StreetNVSUnit_ImageEmbedderFused().process(
        pipe, images[0] if target_anchor is None else target_anchor, noise, **options
    )
    refs = StreetNVSUnit_ReferenceLatents().process(
        pipe, images, fused["latents"], **options
    )
    rgb, mask, depth = conditions
    cond = StreetNVSUnit_COND().process(
        pipe, rgb, mask, depth, refs["camref_latents"], **options
    )
    pipe.vae = None
    release()
    return (
        refs["latents"],
        fused["first_frame_latents"],
        refs["camref_latents"],
        cond["cond_context"],
    )


def text_context(weights, cfg):
    tokens = HuggingfaceTokenizer(
        str(weights / "google/umt5-xxl"), seq_len=512, clean="whitespace"
    )
    prompts = [cfg["caption"], ""] if cfg["guidance"] != 1 else [cfg["caption"]]
    ids, mask = tokens(prompts, return_mask=True, add_special_tokens=True)
    print("Encoding text with UMT5 on CUDA", flush=True)
    ctx = encode_tokens(weights, ids, mask, WanTextEncoder)
    release()
    return ctx


def sample_window(pipe, cfg, cams, nref, weights, ctx, resident_blocks, conditioning):
    n, w, h, steps = cfg["frames"], cfg["width"], cfg["height"], cfg["steps"]
    device = torch.cuda.get_device_name()
    latents, first_frame, refs, cond_context = conditioning
    tids = torch.zeros(nref, dtype=torch.long)
    pipe.scheduler.set_timesteps(steps, denoising_strength=1.0, shift=5.0)
    print("Loading the released StreetNVS denoiser with block paging", flush=True)
    # pread materializes only the selected block's tensors on the host.
    path = weights / "streetnvs.safetensors"
    with ExitStack() as resources:
        ckpt = resources.enter_context(
            safe_open(str(path), framework="pt", device="cpu", backend="pread")
        )
        reader = None
        if cfg.get("weight_paging") == "buffered":
            reader = BlockReader(resources.enter_context(path.open("rb", buffering=0)))
        pipe.geo_dit = load_denoiser(ckpt, h, w, resident_blocks, reader)
        attn = pipe.geo_dit.geo_dit_blocks[0].cam_self_attn
        camera = camera_tokens(
            cams, n, w, h, attn.patches_y, attn.patches_x, pipe.device, pipe.torch_dtype
        )
        del attn
        batched = cfg.get("batch_guidance", False) and cfg["guidance"] != 1
        if batched:
            camera["viewmats"] = camera["viewmats"].expand(2, -1, -1, -1)
            camera["cam_emb"] = camera["cam_emb"].expand(2, -1, -1)
            cond_context = cond_context.expand(2, -1, -1, -1, -1)
        args_model = dict(
            cond_context=cond_context,
            control_camera_dit_input=camera,
            camref_temporal_ids=tids,
        )
        for i, t in enumerate(pipe.scheduler.timesteps):
            ts = t[None].to(device="cuda", dtype=DTYPE)
            print(f"StreetNVS flow step {i + 1}/{steps} on {device}", flush=True)
            if batched:
                pos, neg = model_fn_wan_video(
                    pipe.geo_dit,
                    latents.expand(2, -1, -1, -1, -1),
                    ts,
                    ctx,
                    **args_model,
                ).chunk(2)
                prediction = neg + cfg["guidance"] * (pos - neg)
            else:
                prediction = model_fn_wan_video(
                    pipe.geo_dit, latents, ts, ctx[0:1], **args_model
                )
                if cfg["guidance"] != 1:
                    neg = model_fn_wan_video(
                        pipe.geo_dit, latents, ts, ctx[1:2], **args_model
                    )
                    prediction = neg + cfg["guidance"] * (prediction - neg)
            latents = pipe.scheduler.step(prediction, t, latents)
            latents[:, :, :nref] = refs
            latents[:, :, nref : nref + 1] = first_frame
        pipe.geo_dit = None
        del reader
    del args_model, camera, cond_context, refs, first_frame
    release()
    print("Decoding StreetNVS target latents", flush=True)
    pipe.vae = vae_model(weights)
    decoded = pipe.vae.decode(latents[:, :, nref:], device="cuda")
    if not torch.isfinite(decoded).all():
        raise ValueError("Non-finite output from the StreetNVS decoder")
    frames = pipe.vae_output_to_video(decoded)
    torch.cuda.synchronize()
    if len(frames) != n:
        raise RuntimeError("Incomplete decoded clip")
    pipe.vae = None
    release()
    return frames


def run(args):
    start = time.perf_counter()
    cfg = json_file(args.experiment)
    n, w, h, steps = cfg["frames"], cfg["width"], cfg["height"], cfg["steps"]
    if n not in (49, 81) or h % 32 or w % 32:
        raise ValueError("StreetNVS requires 49 or 81 frames and H/W divisible by 32.")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    root = args.cache / "data/pandaset" / cfg["sequence"]
    frames_dir = args.cache / "data/street-conditions" / args.experiment.stem
    record = json_file(frames_dir / "camera.json")
    if record["size"] != [w, h] or len(record["target_c2w_m"]) != n:
        raise ValueError("Rerun scene.py for this preset")
    cams = view_calibration(record, w, h)
    images = [
        Image.fromarray(rgb_image(root / "camera" / cam / "00.jpg", (w, h)))
        for cam in SENSORS
    ]

    def read_frames(kind):
        result = []
        for i in range(n):
            with Image.open(frames_dir / f"{kind}-{i:02d}.png") as image:
                result.append(image.convert("RGB"))
        return result

    weights = args.cache / "weights"
    ctx = text_context(weights, cfg)
    pipe = StreetNVSPipeline(device="cuda", torch_dtype=DTYPE)
    print(
        "Encoding the five camera references and LiDAR RGB, mask and depth sequence",
        flush=True,
    )
    conds = [read_frames(s) for s in ("rgb", "mask", "depth")]
    latents, first_frame, refs, cond_context = condition(
        pipe, cfg, images, conds, weights
    )
    del conds
    frames = sample_window(
        pipe,
        cfg,
        cams,
        len(images),
        weights,
        ctx,
        args.resident_blocks,
        (latents, first_frame, refs, cond_context),
    )
    elapsed = time.perf_counter() - start
    sources = [
        Image.fromarray(
            rgb_image(root / "camera/front_camera" / f"{i:02d}.jpg", (w, h))
        )
        for i in range(n)
    ]
    run_record = dict(
        experiment=cfg,
        gpu=device,
        torch=torch.__version__,
        python=platform.python_version(),
        cuda_runtime=torch.version.cuda,
        resident_blocks=args.resident_blocks,
        decoded_frames=n,
        model_calls=steps * (1 if cfg["guidance"] == 1 else 2),
        seconds_including_model_loads=round(elapsed, 2),
        peak_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        diffsynth=version("diffsynth"),
        streetnvs_revision="fd002eafa62589bd84d44f87e4fc8461fcec3354",
        diffsynth_revision="273143136cd6486a3a747e067dbec96b8c8652da",
        camera=record,
        weights=json_file(ROOT / "street-weights.lock.json"),
        preview_stride=3,
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        write_outputs(
            stage,
            sources,
            frames,
            cfg["fps"],
            "PandaSet | recorded front camera",
            "StreetNVS | virtual chase camera",
            preview_stride=3,
        )
        run_record["artifact_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(stage.iterdir())
        }
        (stage / "run.json").write_text(json.dumps(run_record, indent=2) + "\n")
        stage.rename(args.output)
    print(f"Wrote {n} frames to {args.output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument(
        "--experiment", type=Path, default=ROOT / "examples/streetnvs-pandaset.json"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resident-blocks", type=int, choices=range(31), default=3)
    with torch.inference_mode():
        run(p.parse_args())
