"""Groupwise symmetric INT4 transport for replicated BF16 QSA index pages."""
import logging
import time

import torch
import triton
import triton.language as tl

from qwen_kv_tune import QSA_TILE, active

log = logging.getLogger(__name__)
GROUP = 128
BLOCK = 64


@triton.jit
def _codec(flat, indices, wire, scales, page_words: tl.constexpr,
           layer_stride: tl.constexpr,
           groups_per_layer, layers: tl.constexpr, restore: tl.constexpr,
           group_size: tl.constexpr, block: tl.constexpr):
    group = tl.program_id(0)
    layer = tl.program_id(1)
    lane = tl.arange(0, block)
    page = tl.load(indices + group // (page_words // group_size))
    src = layer * layer_stride + page * page_words + (group % (page_words // group_size)) * group_size + lane * 2
    offset = layer * groups_per_layer + group
    code = wire + layers * groups_per_layer * 4 + offset * block + lane
    if restore:
        scale = tl.load(scales + offset)
        packed = tl.load(code).to(tl.int32)
        tl.store(flat + src, ((packed & 15) - 8).to(tl.float32) * scale)
        tl.store(flat + src + 1, ((packed >> 4) - 8).to(tl.float32) * scale)
    else:
        a = tl.load(flat + src).to(tl.float32)
        b = tl.load(flat + src + 1).to(tl.float32)
        peak = tl.max(tl.maximum(tl.abs(a), tl.abs(b)), 0)
        scale = tl.where(peak > 0.0, peak / 7.0, 1.0)
        a, b = a / scale, b / scale
        qa = tl.minimum(7, tl.maximum(-7, tl.where(a < 0, -tl.floor(-a + 0.5), tl.floor(a + 0.5)))).to(tl.int32) + 8
        qb = tl.minimum(7, tl.maximum(-7, tl.where(b < 0, -tl.floor(-b + 0.5), tl.floor(b + 0.5)))).to(tl.int32) + 8
        tl.store(scales + offset, scale)
        tl.store(code, qa | (qb << 4))


@triton.jit
def _codec_tiled(flat, indices, wire, scales, page_words: tl.constexpr,
                 layer_stride: tl.constexpr, groups_per_layer,
                 layers: tl.constexpr, restore: tl.constexpr, tile: tl.constexpr):
    layer = tl.program_id(1)
    group = tl.program_id(0) * tile + tl.arange(0, tile)
    lane = tl.arange(0, 64)
    mask = group < groups_per_layer
    page = tl.load(indices + group // (page_words // 128), mask, other=0)
    source = (layer * layer_stride + page * page_words + (group % (page_words // 128)) * 128)
    source = source[:, None] + 2 * lane[None, :]
    offset = layer * groups_per_layer + group
    codes = wire + layers * groups_per_layer * 4 + 64 * offset[:, None] + lane[None, :]
    if restore:
        scale = tl.load(scales + offset, mask, other=0)[:, None]
        packed = tl.load(codes, mask[:, None], other=0).to(tl.int32)
        tl.store(flat + source, ((packed & 15) - 8).to(tl.float32) * scale, mask[:, None])
        tl.store(flat + source + 1, ((packed >> 4) - 8).to(tl.float32) * scale, mask[:, None])
    else:
        a = tl.load(flat + source, mask[:, None], other=0).to(tl.float32)
        b = tl.load(flat + source + 1, mask[:, None], other=0).to(tl.float32)
        peak = tl.max(tl.maximum(tl.abs(a), tl.abs(b)), 1)
        scale = tl.where(peak > 0.0, peak / 7.0, 1.0)
        a, b = a / scale[:, None], b / scale[:, None]
        qa = tl.minimum(7, tl.maximum(-7, tl.where(a < 0, -tl.floor(-a + 0.5), tl.floor(a + 0.5)))).to(tl.int32) + 8
        qb = tl.minimum(7, tl.maximum(-7, tl.where(b < 0, -tl.floor(-b + 0.5), tl.floor(b + 0.5)))).to(tl.int32) + 8
        tl.store(scales + offset, scale, mask)
        tl.store(codes, qa | (qb << 4), mask[:, None])


class QSAInt4:
    def __init__(self, pool, replica):
        self.flat = pool.qsa_compressed_flat
        self.page_words = replica.page_words
        self.layers = replica.layers
        self.tiled_verified = set()
        if self.page_words % GROUP:
            raise ValueError("QSA INT4 requires full quantization groups per page")

    def size(self, pages):
        return pages * self.layers * (self.page_words // GROUP) * (BLOCK + 4)

    def apply(self, indices, wire, room, *, restore):
        begin = time.perf_counter()
        groups = indices.numel() * (self.page_words // GROUP)
        raw = indices.numel() * self.layers * self.page_words * 2
        if wire.numel() != self.size(indices.numel()):
            raise ValueError("QSA INT4 payload length mismatch")
        tiled = indices.numel() >= 32 and active(room, QSA_TILE)
        args = (self.flat, indices, wire, wire[:self.layers * groups * 4].view(torch.float32),
                self.page_words, self.flat.stride(0), groups, self.layers, restore)
        if tiled:
            _codec_tiled[(triton.cdiv(groups, 4), self.layers)](*args, 4, num_warps=2)
            if not restore and groups not in self.tiled_verified:
                reference = torch.empty_like(wire)
                _codec[(groups, self.layers)](
                    self.flat, indices, reference, reference[:self.layers * groups * 4].view(torch.float32),
                    self.page_words, self.flat.stride(0), groups, self.layers, False, GROUP, BLOCK, num_warps=1,
                )
                if not torch.equal(reference, wire):
                    raise ValueError("Tiled QSA produced different wire bytes")
                self.tiled_verified.add(groups)
                log.info("QWEN_QSA_TILED_VERIFIED room=%d groups=%d", room, groups)
        else:
            _codec[(groups, self.layers)](*args, GROUP, BLOCK, num_warps=1)
        log.info("QWEN_QSA_FRAME_%s room=%d raw=%d wire=%d %s_ms=%.3f",
                 "RESTORE" if restore else "SEND", room, raw, wire.numel(),
                 "unpack" if restore else "pack", (time.perf_counter() - begin) * 1000)
