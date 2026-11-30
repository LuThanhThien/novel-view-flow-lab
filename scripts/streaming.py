"""Page public Wan-family model weights through CUDA on low-memory Linux hosts."""

import gc
import mmap
from pathlib import Path
import torch

DTYPE = torch.bfloat16


def release():
    gc.collect()
    torch.cuda.empty_cache()


def mapped(path: Path):
    # A writable private mapping can reserve the file size as committed RAM.
    # The shared backing is only read; all computation uses copies on CUDA.
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def encode_tokens(weights, ids, mask, encoder_class):
    with torch.device("meta"):
        encoder = encoder_class().eval()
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
    for i, length in enumerate(mask.sum(1).tolist()):
        x[i, int(length) :] = 0
    return x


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
