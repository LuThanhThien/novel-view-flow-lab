"""Run the authors' neural modules with weights paged from disk on a small GPU."""

import gc
import mmap
from pathlib import Path

import torch
from safetensors.torch import load_file
from diffsynth.models.utils import init_weights_on_device
from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_image_encoder import WanImageEncoder
from diffsynth.models.wan_video_text_encoder import WanTextEncoder
from diffsynth.models.wan_video_vae import WanVideoVAE
from diffsynth.prompters.wan_prompter import HuggingfaceTokenizer
from flashrender_utils.model_utils import adjust_to_FlashRender

DTYPE = torch.bfloat16


def release():
    gc.collect()
    torch.cuda.empty_cache()


def mapped(path: Path):
    # A writable private mapping can reserve the file size as committed RAM.
    # The shared backing is only read; all computation uses copies on CUDA.
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def text_features(weights, caption):
    """Gather the prompt's vocabulary rows and visit each encoder block once."""
    tokenizer = HuggingfaceTokenizer(
        str(weights / "google/umt5-xxl"), seq_len=512, clean="whitespace"
    )
    ids, mask = tokenizer(caption, return_mask=True, add_special_tokens=True)
    with torch.device("meta"):
        encoder = WanTextEncoder().eval()
    encoder.load_state_dict(
        mapped(weights / "models_t5_umt5-xxl-enc-bf16.pth"), assign=True
    )
    # The model's table is ~2 GiB. Only these rows are needed.
    x = encoder.token_embedding(ids).to(device="cuda", dtype=DTYPE)
    mask = mask.cuda()
    for block in encoder.blocks:
        block.to(device="cuda", dtype=DTYPE)
        x = block(x, mask)
        block.to_empty(device="meta")
    x = encoder.norm.to(device="cuda", dtype=DTYPE)(x)
    x[:, int(mask.sum().item()) :] = 0
    return x


def image_features(weights, first_frame):
    with init_weights_on_device():
        encoder = WanImageEncoder().eval()
    state = encoder.state_dict_converter().from_civitai(
        mapped(weights / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")
    )
    encoder.load_state_dict(state, assign=True)
    del state
    encoder.to(device="cuda", dtype=DTYPE)
    return encoder.encode_image([first_frame.cuda()]).to(DTYPE)


def load_vae(weights):
    with init_weights_on_device():
        model = WanVideoVAE().eval()
    state = model.state_dict_converter().from_civitai(
        mapped(weights / "Wan2.1_VAE.pth")
    )
    model.load_state_dict(state, assign=True)
    return model.to(device="cuda", dtype=DTYPE)


def page_block(block):
    # Keep references to the original file-backed tensors. Restoring them after
    # the forward pass avoids copying GPU weights back to a host allocation.
    backed = block.state_dict()

    def load(module, args):
        module.to(device="cuda", dtype=DTYPE)

    def unload(module, args, output):
        module.load_state_dict(backed, assign=True)

    block.register_forward_pre_hook(load)
    block.register_forward_hook(unload)


def load_dit(weights, resident_blocks, checkpoint="meanflow_epoch_20.safetensors"):
    base = load_file(weights / "diffusion_pytorch_model.safetensors", device="cpu")
    state, config = WanModel.state_dict_converter().from_civitai(base)
    with init_weights_on_device():
        model = adjust_to_FlashRender(
            WanModel(**config), cfg=None, training=False
        ).eval()
    update = load_file(weights / checkpoint, device="cpu")
    state.update(
        {k: v for k, v in update.items() if not k.startswith("alignment_loss.")}
    )
    # The released checkpoint replaces selected base weights. Strict loading
    # catches missing pretrained layers and accidental use of a wrong base.
    model.load_state_dict(state, strict=True, assign=True)
    for name, part in model.named_children():
        if name != "blocks":
            part.to(device="cuda", dtype=DTYPE)
    for i, block in enumerate(model.blocks):
        if i < resident_blocks:
            block.to(device="cuda", dtype=DTYPE)
        else:
            page_block(block)
    return model
