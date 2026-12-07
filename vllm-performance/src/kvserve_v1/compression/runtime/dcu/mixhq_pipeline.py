"""Composable DCU paged KV compression: [Hadamard] → MixHQ → P1 BitPack4.

Uses the original P0 HIP Hadamard and MixHQ kernels and the independently
validated P1 HIP BitPack / BitUnpack, not a reimplementation of their output.
The v1 layout is intentionally restricted to Qwen3-8B BF16 dense KV pages.
The caller owns Mooncake registration, page lifetimes, and transfer events.
"""
from __future__ import annotations

import torch

from . import EncodedPages
from .native_operators import p0_ops, p1_ops, run_pack, run_unpack


class ComposablePagedRuntime:
    """One reusable arena per runtime; operations are serialized on its stream.

    Wire per complete logical block:
      [P1 16-byte header | 4-bit codes] [BF16 minima] [BF16 scales].
    The P1 frame covers all 36 layers in deterministic layer, K/V, token, head
    order. MixHQ token-axis minima and scales are per 1024-element row.
    Full profile and page identity are validated by the Connector/Store.
    """

    def __init__(self, tensors, wire, stream, batch_size, *, profile,
                 encode=True, native=False, receive_stride=None):
        if native:
            raise ValueError("Composable HIP operators cannot use INT4's native submit plan")
        if profile.quantizer != "mixhq" or profile.codec != "bitpack4" or profile.bits != 4:
            raise ValueError("Only the verified MixHQ+BitPack4 codec is available")
        if profile.transformer not in ("identity", "hadamard"):
            raise ValueError("Unsupported composable transformer")
        tensors = tuple(tensors)
        if len(tensors) != 36:
            raise ValueError("DCU composed profile requires 36 FullAttention layers")
        device = tensors[0].device
        blocks = int(tensors[0].shape[0])
        if (wire.dtype != torch.uint8 or wire.device != device or wire.ndim != 2
                or not wire.is_contiguous() or not 1 <= batch_size <= wire.shape[0]):
            raise ValueError("Invalid DCU composed profile wire buffer")
        supported_layouts = ((2, 64, 8, 128), (2, 8, 64, 128))
        page_bytes = 256 * 1024
        bases = []
        layouts = []
        for tensor in tensors:
            addr = tensor.data_ptr()
            storage = tensor.untyped_storage()
            # HCU LBNHC reports [B,2,64,8,128], but physical strides may
            # store heads before tokens: (131072,65536,128,8192,1).
            # Validate dense physical storage rather than PyTorch's logical
            # is_contiguous(); canonical.copy_ handles the actual strides.
            expected_stride = 1
            dense = True
            for stride, extent in sorted(
                (int(st), int(n)) for st, n in
                zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1
            ):
                if stride != expected_stride:
                    dense = False
                    break
                expected_stride *= extent
            if (tensor.device != device or tensor.dtype != torch.bfloat16
                    or tuple(tensor.shape[1:]) not in supported_layouts
                    or tensor.shape[0] != blocks or not dense
                    or tensor.stride(0) * 2 != page_bytes
                    or addr + blocks * page_bytes > storage.data_ptr() + storage.nbytes()):
                raise ValueError(
                    "Composable profile requires contiguous Qwen3-8B BF16 HCU KV pages; "
                    f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
                )
            bases.append(addr)
            layouts.append(tuple(tensor.shape[1:]))
        if len(set(bases)) != len(bases):
            raise ValueError("Duplicate KV tensor storage")
        self.tensors, self.device, self.blocks = tensors, device, blocks
        self.page_layouts = tuple(layouts)
        self.stream, self.wire, self.batch_size = stream, wire, batch_size
        self.profile, self.enable_hadamard = profile, profile.transformer == "hadamard"
        self.raw_bytes = 36 * page_bytes
        self.count = self.raw_bytes // 2
        self.code_bytes = self.count // 2
        self.frame_bytes = 16 + self.code_bytes
        self.meta_groups = 36 * (2 * 64)
        self.meta_each_bytes = self.meta_groups * 2
        self.payload_bytes = self.frame_bytes + 2 * self.meta_each_bytes
        if profile.payload_bytes(self.raw_bytes) != self.payload_bytes:
            raise ValueError("Composable profile's wire budget disagrees with stage framing")
        self.stride = wire.stride(0)
        self.receive_stride = receive_stride or self.stride
        if (self.stride < self.payload_bytes or self.receive_stride < self.payload_bytes
                or self.receive_stride * batch_size > wire.numel()):
            raise ValueError("Insufficient wire capacity for composed operator payload")
        self.vectors = tuple(tuple(base + block * page_bytes for base in bases)
                             for block in range(blocks))
        self.lengths = (page_bytes,) * 36
        self.encoder = self.native = self.native_plan = self.restore = None

        # Load the actual HIP kernels during construction. Missing operator
        # binaries must be fatal, not silently replaced with generic PyTorch.
        self.p0 = p0_ops()
        p1_ops()
        with torch.cuda.device(device):
            self.signs = torch.ones((1, 1, 8, 128), dtype=torch.bfloat16, device=device)
            self.canonical = torch.empty((36, 1, 128, 8, 128), dtype=torch.bfloat16, device=device)
            self.transformed = torch.empty_like(self.canonical)
            self.dequantized = torch.empty_like(self.transformed)
            self.codes = torch.empty(self.transformed.shape, dtype=torch.uint8, device=device)
            self.minimum = torch.empty((36, 128), dtype=torch.bfloat16, device=device)
            self.scale = torch.empty_like(self.minimum)
            self.maximum = torch.empty_like(self.minimum)
            self.work = torch.empty_like(self.minimum)

    def block_id(self, addresses, lengths):
        if len(addresses) != 36 or tuple(map(int, lengths)) != self.lengths:
            raise ValueError("Incomplete or altered KV page descriptor")
        block, remainder = divmod(int(addresses[0]) - self.vectors[0][0], 256 * 1024)
        if remainder or not 0 <= block < self.blocks or tuple(map(int, addresses)) != self.vectors[block]:
            raise ValueError("Unregistered KV block addresses")
        return block

    def _encode_one(self, slot: int, block: int):
        for layer, tensor in enumerate(self.tensors):
            # Normalize the actual HCU page to MixHQ's [K/V, token, head, dim].
            # Some HCU images use [K/V, head, token, dim]. Never flatten them
            # as if their physical row order were logical token order.
            source = tensor[block]
            if self.page_layouts[layer] == (2, 8, 64, 128):
                source = source.permute(0, 2, 1, 3)
            canonical = self.canonical[layer].view(2, 64, 8, 128)
            canonical.copy_(source)
            scratch = self.transformed[layer]
            if self.enable_hadamard:
                self.p0.kvserve_signed_hadamard_out(self.canonical[layer], self.signs, scratch)
            else:
                scratch.copy_(self.canonical[layer])
            self.p0.mixhq_quantize_out(
                scratch, self.codes[layer], self.minimum[layer], self.scale[layer],
                self.maximum[layer], self.work[layer], False, 15
            )
        target = self.wire[slot]
        run_pack(self.codes.flatten(), target[:self.frame_bytes], self.count, self.stream)
        target[self.frame_bytes:self.frame_bytes + self.meta_each_bytes].copy_(
            self.minimum.flatten().view(torch.uint8)
        )
        start = self.frame_bytes + self.meta_each_bytes
        target[start:start + self.meta_each_bytes].copy_(
            self.scale.flatten().view(torch.uint8)
        )

    def encode(self, block_ids):
        if (len(block_ids) > self.batch_size or any(type(block) is not int or
                not 0 <= block < self.blocks for block in block_ids)):
            raise ValueError("Invalid composed runtime encode block IDs")
        with torch.cuda.stream(self.stream):
            for slot, block in enumerate(block_ids):
                self._encode_one(slot, block)
            event = torch.cuda.Event()
            event.record(self.stream)
        return EncodedPages(event, self.wire.data_ptr(), self.stride, self.payload_bytes)

    def encode_vectors(self, addresses, sizes, start, end):
        if not 0 <= start <= end <= len(addresses) or len(addresses) != len(sizes):
            raise ValueError("Invalid composed runtime block vector range")
        return self.encode([self.block_id(addresses[i], sizes[i]) for i in range(start, end)])

    def _decode_one(self, slot: int, block: int):
        flat = self.wire.view(-1)
        offset = slot * self.receive_stride
        payload = flat[offset:offset + self.payload_bytes]
        run_unpack(payload[:self.frame_bytes], self.codes.flatten(), self.count, self.stream)
        self.minimum.flatten().view(torch.uint8).copy_(
            payload[self.frame_bytes:self.frame_bytes + self.meta_each_bytes]
        )
        start = self.frame_bytes + self.meta_each_bytes
        self.scale.flatten().view(torch.uint8).copy_(payload[start:start+self.meta_each_bytes])
        for layer, tensor in enumerate(self.tensors):
            self.p0.mixhq_dequantize_out(
                self.codes[layer], self.minimum[layer], self.scale[layer],
                False, self.dequantized[layer]
            )
            canonical = self.canonical[layer]
            if self.enable_hadamard:
                self.p0.kvserve_inverse_signed_hadamard_out(
                    self.dequantized[layer], self.signs, canonical
                )
            else:
                canonical.copy_(self.dequantized[layer])
            target = canonical.view(2, 64, 8, 128)
            if self.page_layouts[layer] == (2, 8, 64, 128):
                target = target.permute(0, 2, 1, 3)
            tensor[block].copy_(target)

    def decode(self, entries):
        if any(type(slot) is not int or type(block) is not int or
               not 0 <= slot < self.wire.shape[0] or not 0 <= block < self.blocks
               for slot, block in entries):
            raise ValueError("Invalid composed runtime decode block IDs")
        with torch.cuda.stream(self.stream):
            for slot, block in entries:
                self._decode_one(slot, block)
            event = torch.cuda.Event()
            event.record(self.stream)
        return event

    def close(self):
        self.stream.synchronize()
