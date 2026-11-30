"""Page contiguous BF16 safetensors blocks without a fresh host allocation per tensor."""

import json
import math
import os

import torch


class BlockReader:
    def __init__(self, file, prefix="geo_dit_blocks.", device="cuda"):
        self.file = file
        file.seek(0)
        header_size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(header_size))
        self.data_start = 8 + header_size
        self.blocks = {}
        for key, spec in header.items():
            if key.startswith(prefix):
                index, name = key[len(prefix) :].split(".", 1)
                if spec["dtype"] != "BF16":
                    raise ValueError(f"Expected a BF16 transformer weight, got {key}")
                self.blocks.setdefault(int(index), {})[name] = spec
        self.ranges = {}
        for index, entries in self.blocks.items():
            spans = sorted(v["data_offsets"] for v in entries.values())
            start, end = spans[0][0], spans[-1][1]
            if start % 2 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError(f"Block {index} is not contiguous in the checkpoint")
            self.ranges[index] = (start, end)
        length = max(end - start for start, end in self.ranges.values())
        # Read repeatedly into the very same pages on the host. Assigning one device
        # buffer to sequential blocks also avoids allocator churn between forwards.
        self.host = torch.empty(length // 2, dtype=torch.bfloat16)
        self.target = torch.empty(length // 2, dtype=torch.bfloat16, device=device)
        self.bytes = memoryview(self.host.view(torch.uint8).numpy())

    def load(self, index):
        start, end = self.ranges[index]
        n = end - start
        filled = 0
        while filled < n:
            count = os.preadv(
                self.file.fileno(),
                [self.bytes[filled:n]],
                self.data_start + start + filled,
            )
            if not count:
                raise EOFError(f"Short weight block {index}")
            filled += count
        # The synchronized copy and the model forward share the default CUDA stream.
        # The host buffer may be reused immediately after this copy returns.
        self.target[: n // 2].copy_(self.host[: n // 2])

    def attach(self, block, index):
        start, _ = self.ranges[index]
        params = {}
        for name, spec in self.blocks[index].items():
            a, b = spec["data_offsets"]
            if (b - a) // 2 != math.prod(spec["shape"]):
                raise ValueError(f"Invalid serialized weight size: {name}")
            params[name] = self.target[(a - start) // 2 : (b - start) // 2].view(
                spec["shape"]
            )
        block.load_state_dict(params, strict=True, assign=True)

        def before(module, args):
            self.load(index)

        block.register_forward_pre_hook(before)
