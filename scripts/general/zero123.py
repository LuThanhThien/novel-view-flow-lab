"""Sample the six fixed novel views of Zero123++ v1.1 with the authors' pipeline."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    UNet2DConditionModel,
)
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import DEFAULT_CACHE, ROOT
from streaming import mapped
from infer import write_outputs


def isolate(image, vertices):
    scale = 4
    alpha = Image.new("L", (image.width * scale, image.height * scale))
    ImageDraw.Draw(alpha).polygon(
        [(x * scale, y * scale) for x, y in vertices], fill=255
    )
    alpha = alpha.resize(image.size, Image.Resampling.LANCZOS)
    rgba = image.convert("RGBA")
    rgba.putalpha(alpha)
    obj = rgba.crop(alpha.getbbox())
    side = round(max(obj.size) / 0.86)
    canvas = Image.new("RGBA", (side, side))
    canvas.paste(obj, ((side - obj.width) // 2, (side - obj.height) // 2))
    return canvas


def load_model(root, subdir, model_class, config_class=None):
    folder = root / subdir
    if config_class:
        cfg = config_class.from_pretrained(str(folder), local_files_only=True)
    else:
        cfg = model_class.load_config(str(folder))
    with init_empty_weights():
        model = model_class(cfg) if config_class else model_class.from_config(cfg)
    names = list(folder.glob("*.bin"))
    if len(names) != 1:
        raise RuntimeError(f"Expected one pinned weight file in {folder}")
    state = mapped(names[0])
    if hasattr(model, "_convert_deprecated_attention_blocks"):
        model._convert_deprecated_attention_blocks(state)
    for key in set(state) - set(model.state_dict()):
        if key.endswith(".position_ids"):
            state.pop(key)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def run(args):
    cfg = json.loads(args.experiment.read_text())
    if args.output.exists():
        raise FileExistsError(args.output)
    weights = args.cache / "weights"
    root = weights / "zero123plus-v1.1"
    code = weights / "zero123plus-code/pipeline.py"
    spec = importlib.util.spec_from_file_location("zero123_author_pipeline", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Pipeline(module.Zero123PlusPipeline):
        @property
        def device(self):
            return torch.device("cuda")

        @property
        def _execution_device(self):
            return torch.device("cuda")

    src = args.experiment.parent / cfg["image"]
    with Image.open(src) as im:
        obj = isolate(im, cfg["object_outline_px"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print("Loading the authors' VAE and image/text encoders on CUDA", flush=True)

    def gpu(m):
        return m.to(device="cuda", dtype=torch.float16)

    vae = gpu(load_model(root, "vae", AutoencoderKL))
    vae.enable_tiling()
    text = gpu(load_model(root, "text_encoder", CLIPTextModel, CLIPTextConfig))
    vision = gpu(
        load_model(
            root, "vision_encoder", CLIPVisionModelWithProjection, CLIPVisionConfig
        )
    )
    unet = load_model(root, "unet", UNet2DConditionModel)
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        str(root / "scheduler"), timestep_spacing="trailing", local_files_only=True
    )
    index = json.loads((root / "model_index.json").read_text())
    pipe = Pipeline(
        vae=vae,
        text_encoder=text,
        vision_encoder=vision,
        unet=unet,
        scheduler=scheduler,
        tokenizer=CLIPTokenizer.from_pretrained(
            str(root / "tokenizer"), local_files_only=True
        ),
        feature_extractor_clip=CLIPImageProcessor.from_pretrained(
            str(root / "feature_extractor_clip"), local_files_only=True
        ),
        feature_extractor_vae=CLIPImageProcessor.from_pretrained(
            str(root / "feature_extractor_vae"), local_files_only=True
        ),
        ramping_coefficients=index["ramping_coefficients"],
    )
    pipe.prepare()
    calls = 0

    def before(m, inputs):
        nonlocal calls
        if not calls:
            text.to_empty(device="meta")
            vision.to_empty(device="meta")
            torch.cuda.empty_cache()
            gpu(unet)
        calls += 1
        if calls == 1 or calls % 5 == 0:
            print(f"Zero123++ denoising step {calls}/{cfg['steps']}", flush=True)

    def after(m, inputs, output):
        if calls == cfg["steps"]:
            unet.to_empty(device="meta")
            torch.cuda.empty_cache()

    pipe.unet.register_forward_pre_hook(before)
    pipe.unet.register_forward_hook(after)
    pipe.set_progress_bar_config(disable=True)
    image = pipe(
        obj,
        width=cfg["width"],
        height=cfg["height"],
        num_inference_steps=cfg["steps"],
        guidance_scale=cfg["guidance"],
        generator=torch.Generator("cuda").manual_seed(cfg["seed"]),
    ).images[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    cw, ch = image.width // 2, image.height // 3
    frames = [
        image.crop((col * cw, row * ch, (col + 1) * cw, (row + 1) * ch))
        for row in range(3)
        for col in range(2)
    ]
    inp = module.to_rgb_image(obj).resize((cw, ch), Image.Resampling.LANCZOS)
    record = dict(
        experiment=cfg,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        weights_manifest_sha256=hashlib.sha256(
            (ROOT / "zero-weights.lock.json").read_bytes()
        ).hexdigest(),
        denoising_steps=calls,
        model_unet_forwards=2 * calls,
        views=6,
        seconds_including_model_loads=round(seconds, 2),
        peak_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )
    if calls != cfg["steps"]:
        raise ValueError("Incomplete sampling sequence")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        write_outputs(
            stage,
            [inp] * 6,
            frames,
            cfg["fps"],
            "Input | isolated object",
            "Zero123++ | fixed views",
        )
        image.save(stage / "six-views.png")
        obj.save(stage / "input-rgba.png")
        record["artifact_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in stage.iterdir()
        }
        (stage / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(args.output)
    print(f"Wrote six novel views to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "examples/zero-coffee.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    with torch.inference_mode():
        run(parser.parse_args())
