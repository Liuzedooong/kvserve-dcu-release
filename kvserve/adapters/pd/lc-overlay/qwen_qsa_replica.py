"""Exact TP2 replication check and node-local fan-out for BF16 QSA pages."""
import logging
import os
import time

import torch
import triton
import triton.language as tl

log = logging.getLogger(__name__)
ENABLED = os.environ.get("QWEN_BENCH_QSA_DEDUP") == "ab"
BLOCK = 1024


def requested(room):
    return ENABLED and room % 2 == 0


@triton.jit
def _copy_pages(flat, packed, indices, layer_stride: tl.constexpr,
                words_per_page: tl.constexpr, count, block: tl.constexpr,
                writeback: tl.constexpr):
    layer = tl.program_id(1)
    x = tl.program_id(0) * block + tl.arange(0, block)
    span = count * words_per_page
    valid = x < span
    page = tl.load(indices + x // words_per_page, valid, other=0)
    offset = layer * layer_stride + page * words_per_page + x % words_per_page
    linear = layer * span + x
    if writeback:
        value = tl.load(packed + linear, valid, other=0)
        tl.store(flat + offset, value, valid)
    else:
        value = tl.load(flat + offset, valid, other=0)
        tl.store(packed + linear, value, valid)


class QSAReplica:
    def __init__(self, pool, runtime, context_length):
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        self.group = get_attn_tp_group()
        self.flat = pool.qsa_compressed_flat.view(torch.int16)
        self.device = runtime.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.page_words = (pool.qsa_compressed_page_size * pool.qsa_index_kv_heads
                           * pool.qsa_index_head_dim)
        self.layers = len(pool.qsa_compressed_k_buffer_pool)
        if (self.group.world_size != 2 or pool.qsa_compressed_flat.dtype != torch.bfloat16
                or pool.qsa_compressed_fp8_k_buffer_pool or not self.flat.is_contiguous()
                or self.flat.device != self.device or self.flat.shape[0] != self.layers
                or self.flat.shape[1] % self.page_words):
            raise ValueError("QSA replication requires a contiguous TP2 BF16 index pool")
        self.pages = self.flat.shape[1] // self.page_words
        self.max_pages = triton.cdiv(context_length, pool.page_size)
        words = self.layers * self.max_pages * self.page_words
        self.local = torch.empty(words, dtype=torch.int16, device=self.device)
        self.shared = torch.empty_like(self.local)
        self.vote = torch.empty(1, dtype=torch.int32, device=self.device)
        self.profile = ["qsa-exact-tp2-v1", self.layers, self.page_words]

    def _indices(self, pages):
        if (not 0 < len(pages) <= self.max_pages or len(set(pages)) != len(pages)
                or any(not 0 < p < self.pages for p in pages)):
            raise ValueError("Invalid QSA replica page list")
        return torch.tensor(pages, dtype=torch.long, device=self.device)

    def _launch(self, indices, packed, writeback):
        count = indices.numel()
        _copy_pages[(triton.cdiv(count * self.page_words, BLOCK), self.layers)](
            self.flat, packed, indices, self.flat.stride(0), self.page_words,
            count, BLOCK, writeback, num_warps=4,
        )

    @torch.inference_mode()
    def compare(self, room, pages, source_event):
        begin = time.perf_counter()
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.stream.wait_event(source_event)
            indices = self._indices(pages)
            words = len(pages) * self.layers * self.page_words
            shared, local = self.shared[:words], self.local[:words]
            self._launch(indices, shared if self.group.rank_in_group == 0 else local, False)
            # The collective consumes bytes. This avoids relying on a backend
            # exposing an int16 transport dtype for the BF16 bit patterns.
            self.group.broadcast(shared.view(torch.uint8), src=0)
            if self.group.rank_in_group == 1:
                self.vote.copy_((shared == local).all().reshape(1))
            self.group.broadcast(self.vote, src=1)
            same = bool(self.vote.item())
        log.info("QWEN_QSA_COMPARE room=%d pages=%d bytes=%d same=%d wall_ms=%.3f",
                 room, len(pages), words * 2, same, (time.perf_counter() - begin) * 1000)
        return same

    @torch.inference_mode()
    def compare_many(self, items, source_event):
        """Keep rank equality exact and return each request's own decision."""
        result = {}
        pending = []
        total = 0
        for room, indices in items:
            if pending and total + len(indices) > self.max_pages:
                result.update(self._compare_chunk(pending, source_event))
                pending, total = [], 0
            pending.append((room, indices))
            total += len(indices)
        if pending:
            result.update(self._compare_chunk(pending, source_event))
        return result

    def _compare_chunk(self, items, source_event):
        if len(items) == 1:
            room, pages = items[0]
            return {room: self.compare(room, pages, source_event)}
        begin = time.perf_counter()
        pages = [page for _, group in items for page in group]
        if len(set(pages)) != len(pages):
            # Separate requests may share physical pages with prefix caching.
            return {room: self.compare(room, group, source_event) for room, group in items}
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.stream.wait_event(source_event)
            indices = self._indices(pages)
            words = len(pages)*self.layers*self.page_words
            shared, local = self.shared[:words], self.local[:words]
            self._launch(indices, shared if self.group.rank_in_group == 0 else local, False)
            self.group.broadcast(shared.view(torch.uint8), src=0)
            votes = torch.empty(len(items), dtype=torch.int32, device=self.device)
            if self.group.rank_in_group == 1:
                equal = (shared == local).view(self.layers,len(pages),self.page_words)
                flags = [piece.all() for piece in equal.split([len(p) for _,p in items], dim=1)]
                votes.copy_(torch.stack(flags))
            self.group.broadcast(votes, src=1)
            same = votes.tolist()
        from qwen_kv_ready import mark_qsa_batch
        mark_qsa_batch([room for room, _ in items],len(items),time.perf_counter()-begin)
        return {room: bool(flag) for (room,_),flag in zip(items,same,strict=True)}

    @torch.inference_mode()
    def distribute_many(self, items):
        chunk = []
        pages = []
        for room, entry in items:
            if chunk and (len(pages) + len(entry) > self.max_pages or not set(pages).isdisjoint(entry)):
                self._distribute_chunk(chunk, pages)
                chunk, pages = [], []
            chunk.append(room)
            pages.extend(entry)
        if chunk:
            self._distribute_chunk(chunk, pages)

    def _distribute_chunk(self, rooms, pages):
        if len(rooms) == 1:
            self.distribute(rooms[0], pages)
            return
        # The pages are still reserved by the scheduler and all TP ranks
        # use the same collective order after the readiness MIN-reduction.
        self.distribute(rooms[0], pages)
        log.info("QWEN_QSA_BATCH_DIST rooms=%s pages=%d", ",".join(map(str, rooms)), len(pages))

    @torch.inference_mode()
    def distribute(self, room, pages):
        begin = time.perf_counter()
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            indices = self._indices(pages)
            words = len(pages) * self.layers * self.page_words
            shared = self.shared[:words]
            if self.group.rank_in_group == 0:
                self._launch(indices, shared, False)
            self.group.broadcast(shared.view(torch.uint8), src=0)
            if self.group.rank_in_group == 1:
                self._launch(indices, shared, True)
            self.stream.synchronize()
        log.info("QWEN_QSA_DISTRIBUTE room=%d pages=%d bytes=%d wall_ms=%.3f",
                 room, len(pages), words * 2, (time.perf_counter() - begin) * 1000)

