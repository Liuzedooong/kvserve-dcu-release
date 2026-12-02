"""Decode the existing INT4 wire format directly into fixed-size BF16 KV pages."""

import numpy as np
import triton
import triton.language as tl


@triton.jit
def _restore(wire, bases, pairs, CODE_BYTES: tl.constexpr,
             STRIDE: tl.constexpr, PAGE_BYTES: tl.constexpr, TILE: tl.constexpr):
    layer = tl.program_id(1)
    entry = tl.program_id(2)
    source = tl.load(pairs + entry * 2).to(tl.int64)
    target = tl.load(pairs + entry * 2 + 1).to(tl.int64)
    if target >= 0:
        # Materialize the row as a full address before indexing the page.
        # Folding the arena offset into a buffer load can wrap beyond 2 GiB.
        row = wire.to(tl.int64) + source * STRIDE
        byte = tl.program_id(0) * TILE + tl.arange(0, TILE)
        packed = tl.load(row.to(tl.pointer_type(tl.uint8)) +
                         layer * (PAGE_BYTES // 4) + byte).to(tl.int32)
        scales = (row + CODE_BYTES).to(tl.pointer_type(tl.float32))
        scale = tl.load(scales + layer * (PAGE_BYTES // 256) + byte // 64)
        low = ((packed & 15) - 8).to(tl.float32) * scale
        high = ((packed >> 4) - 8).to(tl.float32) * scale
        address = tl.load(bases + layer) + target * PAGE_BYTES
        values = tl.interleave(low, high)
        offset = tl.program_id(0) * (2 * TILE) + tl.arange(0, 2 * TILE)
        tl.store(address.to(tl.pointer_type(tl.bfloat16)) + offset, values)


class PagedInt4Restore:
    """Reuse bind-time page bases and descriptor workspace on the caller's stream."""

    def __init__(self, page_templates, num_blocks, bases, desc_host, desc_gpu, *, vectors=None):
        self.page_bytes = page_templates[0][1]
        self.layers = len(page_templates)
        if (self.layers,self.page_bytes) not in ((36,262144),(24,32768),(36,30720),(36,15360)) or any(n != self.page_bytes or ptr % 4 for ptr, n in page_templates):
            raise ValueError("paged restore requires the verified 36-layer Qwen3-8B layout")
        self.base = page_templates[0][0]
        self.lengths = (self.page_bytes,) * self.layers
        self.vectors = vectors if vectors is not None else tuple(
            tuple(ptr + block * n for ptr, n in page_templates)
            for block in range(num_blocks)
        )
        self.code_bytes = self.layers * self.page_bytes // 4
        self.payload_bytes = self.code_bytes + self.layers * self.page_bytes // 64
        self.bases = bases
        self.host = desc_host.view(-1, 2)
        self.device = desc_gpu.view(-1, 2)
        self.host_np = self.host.numpy()

    def block_id(self, addresses, sizes):
        if len(addresses) != self.layers or tuple(sizes) != self.lengths:
            raise ValueError("invalid paged restore lengths")
        block, remainder = divmod(int(addresses[0]) - self.base, self.page_bytes)
        if remainder or not 0 <= block < len(self.vectors) or tuple(addresses) != self.vectors[block]:
            raise ValueError("invalid paged restore destination vector")
        return block

    def _launch(self, wire, stride, count):
        tile = __import__("math").gcd(self.page_bytes//4,1024)
        _restore[(self.page_bytes // (4 * tile), self.layers, count)](
            wire, self.bases, self.device, self.code_bytes, stride, self.page_bytes,
            TILE=tile, num_warps=4)

    def warmup(self, wire, stride):
        # Negative target skips reads/writes, while compiling the production specialization.
        self.host_np[0] = (0, -1)
        self.device[:1].copy_(self.host[:1], non_blocking=True)
        self._launch(wire, stride, 1)

    def restore(self, wire, stride, entries, stream):
        if not entries:
            return 0
        if (len(entries) > self.host.shape[0] or stride < self.payload_bytes or stride % 4
                or (max(source for source, _ in entries) + 1) * stride > wire.numel()):
            raise ValueError("paged restore batch exceeds workspace")
        targets = {target for _, target in entries}
        if len(targets) != len(entries):
            # Preserve the old last-write ordering if the worker repeats a
            # destination. A fence protects the pinned descriptor from reuse.
            for entry in entries:
                self.restore(wire, stride, [entry], stream)
                stream.synchronize()
            return len(entries)
        np.copyto(self.host_np[:len(entries)], np.asarray(entries, dtype=np.int64))
        self.device[:len(entries)].copy_(self.host[:len(entries)], non_blocking=True)
        self._launch(wire, stride, len(entries))
        return 1
