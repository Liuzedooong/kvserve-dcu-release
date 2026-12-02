"""Portable GPU grouped INT8 backend for the DCU KVServe integration example.

The legacy fused INT4 kernel remains separate. Both backends expose the same
paged encode/decode, registration layout and CUDA completion-event contract.
This backend uses PyTorch HIP operations for correctness, not peak throughput.
"""
import torch

from . import EncodedPages


class Int8PagedRuntime:
    def __init__(self, tensors, wire, stream, batch_size, *, encode=True,
                 native=False, receive_stride=None):
        if native:
            raise ValueError("INT8 uses portable GPU operators, not INT4 native submission")
        tensors = tuple(tensors)
        if len(tensors) != 36:
            raise ValueError("DCU prototype requires 36 full-attention layers")
        if wire.dtype != torch.uint8 or wire.device.type != "cuda" or wire.ndim != 2:
            raise ValueError("INT8 wire must be a 2D GPU uint8 tensor")
        if not wire.is_contiguous() or not 1 <= batch_size <= wire.shape[0]:
            raise ValueError("Invalid INT8 wire allocation or batch size")
        device = tensors[0].device
        blocks = tensors[0].shape[0]
        page_bytes = 256 * 1024
        bases = []
        for tensor in tensors:
            storage = tensor.untyped_storage()
            address = tensor.data_ptr()
            if (tensor.device != device or tensor.dtype != torch.bfloat16
                    or tensor.ndim != 5 or tensor.shape[0] != blocks
                    or tensor[0].numel() * 2 != page_bytes
                    or tensor.stride(0) * 2 != page_bytes
                    or storage.data_ptr() + storage.nbytes() < address + blocks * page_bytes):
                raise ValueError("INT8 requires the validated dense BF16 KV pages")
            expected = 1
            for stride, length in sorted((s, n) for s, n in zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1):
                if stride != expected:
                    raise ValueError("INT8 requires contiguous physical KV pages")
                expected *= length
            bases.append(address)
        if len(set(bases)) != len(bases):
            raise ValueError("Duplicate INT8 page base")
        self.tensors = tensors
        self.stream = stream
        self.wire = wire
        self.blocks = blocks
        self.batch_size = batch_size
        self.raw_bytes = len(tensors) * page_bytes
        self.code_bytes = self.raw_bytes // 2
        self.scale_bytes = self.raw_bytes // 64
        self.payload_bytes = self.code_bytes + self.scale_bytes
        self.stride = wire.stride(0)
        self.receive_stride = receive_stride or self.stride
        if self.receive_stride < self.payload_bytes or wire.numel() < self.receive_stride * batch_size:
            raise ValueError("INT8 wire cannot hold the configured pages")
        self.vectors = tuple(tuple(base + block * page_bytes for base in bases)
                             for block in range(blocks))
        self.lengths = (page_bytes,) * len(tensors)
        self.encoder = self.native = self.native_plan = None

    def block_id(self, addresses, lengths):
        if len(addresses) != len(self.lengths) or tuple(map(int, lengths)) != self.lengths:
            raise ValueError("INT8 source has incompatible page geometry")
        address = int(addresses[0]); start = int(self.vectors[0][0]); size = self.lengths[0]
        block, remainder = divmod(address-start, size)
        if remainder or not 0 <= block < self.blocks or tuple(map(int, addresses)) != self.vectors[block]:
            raise ValueError("INT8 source does not identify a registered page")
        return block

    def _encode_one(self, slot, block):
        for layer, tensor in enumerate(self.tensors):
            values = tensor[block].reshape(-1).float().reshape(-1, 128)
            max_abs = values.abs().amax(dim=-1)
            scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
            quantized = torch.round(values / scales[:, None]).clamp(-127, 127).to(torch.int8)
            code_begin = layer * tensor[block].numel()
            code_end = code_begin + tensor[block].numel()
            scale_begin = self.code_bytes + layer * scales.numel() * 4
            scale_end = scale_begin + scales.numel() * 4
            self.wire[slot, code_begin:code_end].copy_(quantized.view(torch.uint8).flatten())
            self.wire[slot, scale_begin:scale_end].copy_(scales.contiguous().view(torch.uint8))

    def encode(self, block_ids):
        if len(block_ids) > self.batch_size or any(not 0 <= int(b) < self.blocks for b in block_ids):
            raise ValueError("Invalid INT8 encode block identifiers")
        with torch.cuda.stream(self.stream):
            for slot, block in enumerate(block_ids):
                self._encode_one(slot, int(block))
            event = torch.cuda.Event()
            event.record(self.stream)
        return EncodedPages(event, self.wire.data_ptr(), self.stride, self.payload_bytes)

    def encode_vectors(self, addresses, sizes, start, end):
        return self.encode([self.block_id(addresses[i], sizes[i]) for i in range(start, end)])

    def decode(self, entries):
        with torch.cuda.stream(self.stream):
            flat = self.wire.view(-1)
            for slot, block in entries:
                if not 0 <= slot < self.wire.shape[0] or not 0 <= block < self.blocks:
                    raise ValueError("Invalid INT8 restore block")
                offset = slot * self.receive_stride
                for layer, tensor in enumerate(self.tensors):
                    count = tensor[block].numel()
                    code_begin = offset + layer * count
                    scale_begin = offset + self.code_bytes + layer * count // 128 * 4
                    codes = flat[code_begin:code_begin+count].view(torch.int8).float().reshape(-1, 128)
                    scales = flat[scale_begin:scale_begin+count//128*4].view(torch.float32)
                    restored = (codes * scales[:, None]).reshape(tensor[block].shape).to(torch.bfloat16)
                    tensor[block].copy_(restored)
            event = torch.cuda.Event()
            event.record(self.stream)
        return event

    def close(self):
        self.stream.synchronize()
