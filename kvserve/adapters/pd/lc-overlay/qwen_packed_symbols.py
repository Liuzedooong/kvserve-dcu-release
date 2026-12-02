"""Lossless alternate encoding of the MixHQ symbol stream."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(src, dst, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    lo = tl.load(src + i * 2, i < count, other=0)
    hi = tl.load(src + i * 2 + 1, i < count, other=0)
    tl.store(dst + i, lo | (hi << 4), i < count)


@triton.jit
def _unpack(src, dst, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(src + i, i < count, other=0)
    tl.store(dst + i * 2, value & 15, i < count)
    tl.store(dst + i * 2 + 1, value >> 4, i < count)


class PackedSymbols:
    def __init__(self, runtime, max_symbols):
        self.runtime = runtime
        self.packed = torch.empty(max_symbols // 2, dtype=torch.uint8, device=runtime.device)
        cap = runtime.lib.lc_max_compressed_size(max_symbols // 2)
        self.encoded = torch.empty(cap, dtype=torch.uint8, device=runtime.device)
        self.checked = set()

    def try_encode(self, part, raw, symbols, wire, baseline_size, trace):
        half = symbols // 2
        if symbols % 2:
            raise ValueError("MixHQ packed stream requires symbol pairs")
        _pack[(triton.cdiv(half, 1024),)](raw, self.packed, half, 1024, num_warps=4)
        cap = self.runtime.lib.lc_max_compressed_size(half)
        used = self.runtime._call(self.runtime.encode_device, True, self.packed, half, self.encoded, cap)
        mode, size = (2, used) if used < half else (1, half)
        if size >= baseline_size:
            return baseline_size, 0, size
        wire[:size].copy_(self.encoded[:size] if mode == 2 else self.packed[:half])
        key = (part, symbols, mode)
        if trace or key not in self.checked:
            decoded = torch.empty_like(raw[:symbols])
            self.restore(wire, size, decoded, symbols, mode)
            if not torch.equal(decoded, raw[:symbols]):
                raise RuntimeError("Packed MixHQ symbols differ from their input")
            self.checked.add(key)
        return size, mode, size

    def restore(self, wire, size, raw, symbols, mode):
        half = symbols // 2
        if mode == 2:
            if size < 8 or size >= half or int(wire[:8].view(torch.int64).item()) != half:
                raise ValueError("Invalid packed LC header")
            written = self.runtime._call(self.runtime.decode_device, True, wire, size, self.packed, half)
            if written != half:
                raise ValueError("Invalid packed LC output")
            src = self.packed
        elif mode == 1 and size == half:
            src = wire
        else:
            raise ValueError("Invalid packed MixHQ mode or length")
        _unpack[(triton.cdiv(half, 1024),)](src, raw, half, 1024, num_warps=4)

