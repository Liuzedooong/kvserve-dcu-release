"""The gfx936 group-128 INT4 backend for KVServe's paged runtime."""
from dataclasses import dataclass

import torch

from .operators.paged_encode import FusedInt4Encoder
from .operators.paged_restore import PagedInt4Restore

FORMAT = "dcu-int4-g128-v1"


@dataclass(frozen=True)
class EncodedPages:
    event: torch.cuda.Event
    ptr: int
    stride: int
    page_bytes: int


class PagedRuntime:
    """Encode and restore whole pages on one stream.

    The caller keeps KV pages and the wire buffer leased until completion.
    Store and P/D each own their transfer registrations and I/O completion.
    """

    def __init__(self, tensors, wire, stream, batch_size, *, encode=True,
                 native=False, receive_stride=None):
        tensors = tuple(tensors)
        if len(tensors) != 36:
            raise ValueError("DCU INT4 v1 requires 36 full-attention layers")
        blocks = tensors[0].shape[0]
        device = tensors[0].device
        if not torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx936"):
            raise ValueError("DCU INT4 v1 requires gfx936")
        templates = []
        for tensor in tensors:
            storage = tensor.untyped_storage()
            page_bytes = 256 * 1024
            ptr = tensor.data_ptr()
            if (tensor.device != device or tensor.dtype != torch.bfloat16
                    or tensor.ndim != 5 or tensor.shape[0] != blocks
                    or tensor[0].numel() * 2 != page_bytes
                    or tensor.stride(0) * 2 != page_bytes
                    or storage.data_ptr() + storage.nbytes() < ptr + blocks * page_bytes):
                raise ValueError("DCU INT4 v1 requires fixed dense BF16 pages")
            strides = sorted((s, n) for s, n in zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1)
            expected = 1
            for stride, count in strides:
                if stride != expected:
                    raise ValueError("DCU INT4 v1 requires dense physical pages")
                expected *= count
            templates.append((ptr, page_bytes))
        ranges = sorted(ptr for ptr, _ in templates)
        if any(y-x < blocks*page_bytes for x, y in zip(ranges, ranges[1:])):
            raise ValueError("DCU INT4 page storage overlaps")
        self.wire, self.stream, self.blocks = wire, stream, blocks
        self.raw_bytes = sum(n for _, n in templates)
        self.payload_bytes = self.raw_bytes * 17 // 64
        self.stride = wire.numel() // wire.shape[0]
        self.receive_stride = receive_stride or self.stride
        self.vectors = tuple(tuple(ptr + b*n for ptr, n in templates) for b in range(blocks))
        self.encoder = self.native = self.native_plan = None
        if encode:
            self.encoder = FusedInt4Encoder(templates, blocks, wire, stream, batch_size,
                                           tensor_pages=tensors, wire_stride_bytes=self.stride)
            self.encoder.warmup()
            if native:
                from .operators import scnet_native_submit
                self.native = scnet_native_submit
                fixed = self.encoder.plans[1]
                lengths = tuple(n for _, n in templates)
                self.native_plan = self.native.make_plan(
                    self.vectors, lengths, self.encoder, templates[0][0],
                    self.encoder.page_bytes, blocks, batch_size, self.encoder.kernel.function,
                    stream.cuda_stream, self.encoder.page_bases.data_ptr(), wire.data_ptr(),
                    fixed.grid_x, len(templates), fixed.block_threads, fixed.shared)
        with torch.cuda.stream(stream):
            bases = (self.encoder.page_bases if self.encoder is not None else
                     torch.tensor([ptr for ptr, _ in templates], dtype=torch.int64, device=device))
            count = max(batch_size, wire.shape[0])
            descriptors = torch.empty((count, 2), dtype=torch.int64, pin_memory=True)
            self.restore = PagedInt4Restore(templates, blocks, bases, descriptors,
                                          torch.empty_like(descriptors, device=device),
                                          vectors=self.vectors)
            self.restore.warmup(wire, self.receive_stride)
        stream.synchronize()

    def block_id(self, addresses, lengths):
        return self.restore.block_id(addresses, lengths)

    def _encoded(self):
        event = torch.cuda.Event()
        event.record(self.stream)
        return EncodedPages(event, self.wire.data_ptr(), self.stride, self.payload_bytes)

    def encode(self, block_ids):
        self.encoder.encode(block_ids)
        return self._encoded()

    def encode_vectors(self, addresses, sizes, start, end):
        if self.native is not None:
            result = self.native.encode(self.native_plan, addresses, sizes, start, end)
            if result is None:
                return self._encoded()
            if result is not NotImplemented:
                raise RuntimeError("unexpected native INT4 launch result")
        return self.encode([self.block_id(addresses[i], sizes[i]) for i in range(start, end)])

    def decode(self, entries):
        if any(not 0 <= dst < self.blocks or src < 0 for src, dst in entries):
            raise ValueError("invalid INT4 restore page")
        with torch.cuda.stream(self.stream):
            self.restore.restore(self.wire, self.receive_stride, entries, self.stream)
        event = torch.cuda.Event()
        event.record(self.stream)
        return event

    def close(self):
        self.stream.synchronize()
        self.native_plan = None
        if self.encoder is not None:
            self.encoder.close()

# The legacy INT4 runtime remains a supported backend. New integrations should
# resolve a fixed modular profile rather than importing PagedRuntime directly.
from .profiles import (CompressionProfile, available_profiles, create_paged_runtime,
                       resolve_profile)
