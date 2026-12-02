"""Fused paged BF16 to group-128 INT4 encoding for a Mooncake worker.

The caller validates the registered page geometry and the block vectors before
calling this module. A plan owns immutable page-base and wire-buffer pointers,
holds the source tensors alive, and uses one fixed HIP stream. Dynamic block
IDs are passed as scalar kernel arguments, with two IDs in each int32 value.
The plan is deliberately scoped to its worker lifetime and is not thread-safe.
"""
from __future__ import annotations

import ctypes
import re
import sys

import torch
import triton
import triton.language as tl


FUSED_WARPS = 1


@triton.jit(do_not_specialize=["ids0", "ids1", "ids2", "ids3", "ids4", "ids5", "ids6", "ids7"])
def _fused_encode(page_bases, wire, ids0, ids1, ids2, ids3, ids4, ids5, ids6, ids7,
                  PAGE_GROUPS: tl.constexpr, LAYERS: tl.constexpr, GROUPS: tl.constexpr,
                  WIRE_STRIDE: tl.constexpr = 0):
    page = tl.program_id(1)
    slot = page // LAYERS
    layer = page % LAYERS
    pair = slot // 2
    packed = tl.where(pair == 0, ids0, ids1)
    packed = tl.where(pair == 2, ids2, packed)
    packed = tl.where(pair == 3, ids3, packed)
    packed = tl.where(pair == 4, ids4, packed)
    packed = tl.where(pair == 5, ids5, packed)
    packed = tl.where(pair == 6, ids6, packed)
    packed = tl.where(pair == 7, ids7, packed)
    block = ((packed >> ((slot % 2) * 16)) & 65535).to(tl.int64)
    group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    lane = tl.arange(0, 64)
    source = tl.load(page_bases + layer) + block * PAGE_GROUPS * 256
    source = source.to(tl.pointer_type(tl.uint32))
    word = tl.load(source + group[:, None] * 64 + lane[None, :], mask=group[:, None] < PAGE_GROUPS, other=0)
    x0 = (word & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    x1 = (word >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), 1)
    scale = tl.where(peak > 0, peak / 7.0, 1.0)
    a, b = x0 / scale[:, None], x1 / scale[:, None]
    a = tl.where(a < 0, -tl.floor(-a + .5), tl.floor(a + .5))
    b = tl.where(b < 0, -tl.floor(-b + .5), tl.floor(b + .5))
    a = tl.maximum(-7, tl.minimum(7, a)).to(tl.int32) + 8
    b = tl.maximum(-7, tl.minimum(7, b)).to(tl.int32) + 8
    group_in_slot = layer * PAGE_GROUPS + group
    raw_bytes = PAGE_GROUPS * LAYERS * 256
    stride = WIRE_STRIDE if WIRE_STRIDE > 0 else raw_bytes
    codes = wire + slot * stride
    scales = (codes + raw_bytes // 4).to(tl.pointer_type(tl.float32))
    tl.store(scales + group_in_slot, scale, mask=group < PAGE_GROUPS)
    tl.store(codes + group_in_slot[:, None] * 64 + lane[None, :],
             (a | (b << 4)).to(tl.uint8), mask=group[:, None] < PAGE_GROUPS)


def _verify_kernel_abi(kernel):
    """Check the loaded kernel's exact ABI before calling HIP directly."""
    try:
        ir = kernel.asm["llir"]
        machine = kernel.asm["amdgcn"]
    except (AttributeError, KeyError) as exc:
        raise ValueError("compiled LLVM IR and AMDGCN metadata are required") from exc
    if not isinstance(ir, str) or not isinstance(machine, str):
        raise ValueError("compiled LLVM IR and AMDGCN metadata must be text")
    match = re.search(r'^define\s+amdgpu_kernel\s+void\s+@([^\s(]+)\(', ir, re.MULTILINE)
    if not match or match.group(1).strip('"') != kernel.name:
        raise ValueError("cannot identify the loaded AMDGPU kernel signature")
    start = match.end()
    depth = 1
    end = start
    while end < len(ir) and depth:
        if ir[end] == "(":
            depth += 1
        elif ir[end] == ")":
            depth -= 1
        end += 1
    if depth:
        raise ValueError("unbalanced LLVM kernel signature")
    args = [arg.strip() for arg in ir[start:end - 1].split(",")]
    if (len(args) != 12
            or any(not re.match(r'^ptr\s+addrspace\(1\)', arg) for arg in args[:2])
            or any(not re.match(r'^i32\b', arg) for arg in args[2:10])
            or any(not re.match(r'^ptr\s+addrspace\(1\)', arg) or "readnone" not in arg
                   for arg in args[10:])):
        raise ValueError("unexpected HIP ABI: expected two pointers, eight i32, and two unused pointers")
    segment = re.search(r'^\s*\.kernarg_segment_size:\s*(\d+)\s*$', machine, re.MULTILINE)
    if not segment or int(segment.group(1)) != 64:
        raise ValueError("unexpected AMDGPU kernel argument segment size")


class _FixedHipPlan:
    def __init__(self, hip, kernel, page_bases, wire, stream, page_groups, layers, batch,
                 *, block_threads=256):
        self.hip = hip
        self.kernel = kernel
        self.page_bases = page_bases
        self.wire = wire
        self.stream = stream
        self.grid_x = (page_groups + 7) // 8
        self.grid_y = layers * batch
        self.batch = batch
        self.block_threads = block_threads
        self.function = kernel.function
        self.shared = int(kernel.metadata.shared)
        self.values = [ctypes.c_void_p(page_bases.data_ptr()), ctypes.c_void_p(wire.data_ptr())]
        self.values.extend(ctypes.c_int32(0) for _ in range(8))
        self.values.extend([ctypes.c_void_p(None), ctypes.c_void_p(None)])
        self.arguments = (ctypes.c_void_p * len(self.values))(
            *(ctypes.addressof(value) for value in self.values))

    def __call__(self, block_ids):
        for pair in range(8):
            low_index = pair * 2
            low = block_ids[low_index] if low_index < self.batch else 0
            high = block_ids[low_index + 1] if low_index + 1 < self.batch else 0
            self.values[pair + 2].value = low | (high << 16)
        status = self.hip.hipModuleLaunchKernel(
            self.function, self.grid_x, self.grid_y, 1, self.block_threads, 1, 1, self.shared,
            self.stream.cuda_stream, self.arguments, None)
        if status:
            raise RuntimeError(f"hipModuleLaunchKernel failed with HIP status {status}")


class FusedInt4Encoder:
    """Encode validated Qwen paged KV blocks into preallocated Store wire slots.

    Each template is ``(block_0_address, page_bytes)`` in Store segment order.
    Each next block in a segment must be exactly one page after the prior block.
    The caller must validate every block ID and vector against those templates,
    and keep calls serialized until stream completion. The writer uses its fixed
    private stream and does not perform synchronization in ``encode``. The
    stream is passed explicitly to HIP, regardless of the current Torch stream.
    """
    def __init__(self, page_templates, num_blocks, wire, stream, max_batch=8, tensor_pages=None,
                 *, wire_stride_bytes=None):
        templates = tuple((int(address), int(size)) for address, size in page_templates)
        if not templates:
            raise ValueError("at least one page segment is required")
        addresses, sizes = zip(*templates)
        if (sys.byteorder != "little" or not 1 <= int(max_batch) <= 16
                or not 1 <= int(num_blocks) <= 32768
                or any(address <= 0 or address % 4 or address >= 2**63 for address in addresses)
                or len(set(addresses)) != len(addresses)
                or any(size != sizes[0] for size in sizes)
                or sizes[0] <= 0 or sizes[0] % 256):
            raise ValueError("unsupported fused INT4 page geometry")
        self.layers = len(templates)
        self.page_bytes = sizes[0]
        self.page_groups = self.page_bytes // 256
        self.raw_bytes = self.layers * self.page_bytes
        self.wire_stride_bytes = (self.raw_bytes if wire_stride_bytes is None
                                  else int(wire_stride_bytes))
        self.num_blocks = int(num_blocks)
        self.max_batch = int(max_batch)
        if (not isinstance(wire, torch.Tensor) or wire.dtype != torch.uint8 or not wire.is_cuda
                or not wire.is_contiguous()
                or self.wire_stride_bytes < self.raw_bytes * 17 // 64
                or self.wire_stride_bytes % 4
                or tuple(wire.shape) != (self.max_batch, self.wire_stride_bytes)
                or wire.data_ptr() % 4):
            raise ValueError("wire must be a contiguous, aligned uint8 GPU slot array")
        if tensor_pages is not None:
            tensor_pages = tuple(tensor_pages)
            if (len(tensor_pages) != self.layers
                    or any(not isinstance(tensor, torch.Tensor) or tensor.device != wire.device
                           or tensor.data_ptr() != address
                           for tensor, address in zip(tensor_pages, addresses))):
                raise ValueError("tensor pages do not match the validated page bases")
        if stream.device != wire.device:
            raise ValueError("wire and plan stream must use the same device")
        if torch.cuda.current_device() != wire.device.index:
            raise ValueError("the wire device must be current before creating its plan")
        self.device = wire.device
        self.wire = wire
        self.stream = stream
        self.tensor_pages = tensor_pages
        self.closed = False
        self.kernel = None
        self.plans = {}
        with torch.cuda.stream(stream):
            self.page_bases = torch.tensor(addresses, dtype=torch.int64, device=self.device)

    def warmup(self):
        """Compile using a private zero page, then bind fixed per-batch HIP plans."""
        if self.closed:
            raise RuntimeError("fused encoder is closed")
        if self.kernel is not None:
            return
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("fused encoder's device must be current")
        with torch.cuda.stream(self.stream):
            page = torch.zeros(self.page_bytes // 2, dtype=torch.bfloat16, device=self.device)
            bases = torch.full((self.layers,), page.data_ptr(), dtype=torch.int64, device=self.device)
            kernel = _fused_encode[((self.page_groups + 7) // 8, self.layers)](
                bases, self.wire, 0, 0, 0, 0, 0, 0, 0, 0,
                self.page_groups, self.layers, 8, self.wire_stride_bytes,
                num_warps=FUSED_WARPS)
            self.stream.synchronize()
        if (not isinstance(kernel.function, int) or not kernel.function
                or getattr(kernel.metadata, "warp_size", 64) != 64
                or getattr(kernel.metadata, "num_warps", None) != FUSED_WARPS
                or getattr(kernel.metadata, "global_scratch_size", 0)
                or getattr(kernel.metadata, "profile_scratch_size", 0)):
            raise ValueError("unsupported compiled kernel function or scratch configuration")
        _verify_kernel_abi(kernel)
        hip = ctypes.CDLL("libamdhip64.so")
        hip.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7
            + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
        hip.hipModuleLaunchKernel.restype = ctypes.c_int
        self.plans = {
            batch: _FixedHipPlan(hip, kernel, self.page_bases, self.wire, self.stream,
                                 self.page_groups, self.layers, batch,
                                 block_threads=64 * FUSED_WARPS)
            for batch in range(1, self.max_batch + 1)
        }
        self.kernel = kernel

    def encode(self, block_ids):
        if self.closed or self.kernel is None:
            raise RuntimeError("fused encoder must be warmed up and open")
        block_ids = tuple(int(block) for block in block_ids)
        if not 1 <= len(block_ids) <= self.max_batch:
            raise ValueError("invalid number of paged blocks")
        if any(block < 0 or block >= self.num_blocks for block in block_ids):
            raise ValueError("block ID outside validated page range")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("encode must run with the plan's device current")
        self.plans[len(block_ids)](block_ids)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.stream.synchronize()
        finally:
            self.plans.clear()
            self.kernel = None
            self.page_bases = None
            self.tensor_pages = None
            self.wire = None
