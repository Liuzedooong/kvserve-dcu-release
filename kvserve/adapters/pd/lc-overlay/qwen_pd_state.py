"""Qwen4-Exp state handoff for same-TP, no-prefix-cache SGLang P/D."""
import logging
import os
import time

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

log = logging.getLogger(__name__)


def register_qwen_state(kv_args, kv_pool, req_pool, append_state_component):
    if not isinstance(kv_pool, QSATokenToKVPool):
        return
    if req_pool is None or not req_pool.ngram_pool.enabled:
        raise RuntimeError("Qwen P/D requires an allocated PLE N-gram pool")

    def add(kind, tensors, rows_per_slot):
        if not tensors:
            raise ValueError(f"No buffers for {kind}")
        for tensor in tensors:
            if (not tensor.is_contiguous() or tensor.shape[0] % rows_per_slot
                    or tensor.shape[0] == 0):
                raise ValueError(f"Unexpected tensor layout for {kind}: {tensor.shape}")
        item_lens = [tensor[0].nbytes * rows_per_slot for tensor in tensors]
        append_state_component(
            kv_args, kind, [tensor.data_ptr() for tensor in tensors],
            [tensor.nbytes for tensor in tensors], item_lens, data_format="qwen-pd-v1",
        )

    ple = [req_pool.ngram_pool.context]
    if req_pool.short_conv_pool.enabled:
        ple.extend(req_pool.short_conv_pool.conv_state.unbind())
    add(StateType.QWEN_PLE, ple, 1)
    add(
        StateType.QWEN_QSA_RING,
        [*kv_pool.qsa_key_state_buffer_pool, kv_pool.qsa_rope_position_buffer],
        kv_pool.qsa_compress_ratio,
    )
    add(StateType.QWEN_QSA_PAGES, kv_pool.qsa_compressed_k_buffer_pool,
        kv_pool.qsa_compressed_page_size)
    if kv_pool.qsa_compressed_fp8_k_buffer_pool:
        add(StateType.QWEN_QSA_FP8, kv_pool.qsa_compressed_fp8_k_buffer_pool, 1)

    if os.environ.get("QWEN_PD_LC") == "1":
        kv_args.qwen_lc_pool = kv_pool
    if os.environ.get("QWEN_PD_INT4_GDN") == "1":
        kv_args.qwen_int4_temporal = kv_pool.mamba_pool.mamba_cache.temporal
        if os.environ.get("KVSERVE_PD_PACKET127")=="1":
            kv_args.qwen_int4_conv = kv_pool.mamba_pool.mamba_cache.conv


def qwen_state_blocks(manager, kind, peer, src_indices, dst_indices,
                      src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes):
    src, dst = [int(index) for index in src_indices], [int(index) for index in dst_indices]
    if (peer is None or manager.pp_size != 1 or manager.attn_tp_size != peer.dst_attn_tp_size
            or not src or len(src) != len(dst) or min(src) < 1 or min(dst) < 1):
        raise ValueError(f"Qwen P/D state route mismatch for {kind}: {src=} {dst=}")
    if (not src_ptrs or len(src_ptrs) != len(dst_ptrs)
            or src_sizes != dst_sizes or any((max(src) + 1) * size > span
                                            for size, span in zip(src_sizes, src_lens))):
        raise ValueError(f"Qwen P/D state geometry mismatch for {kind}")
    ranges = []
    for src_index, dst_index in zip(src, dst):
        if ranges:
            prev_src, prev_dst, span = ranges[-1]
            if src_index == prev_src + span and dst_index == prev_dst + span:
                ranges[-1] = (prev_src, prev_dst, span + 1)
                continue
        ranges.append((src_index, dst_index, 1))
    blocks = [
        (src_ptr + src_index * size, dst_ptr + dst_index * size, span * size)
        for src_ptr, dst_ptr, size in zip(src_ptrs, dst_ptrs, src_sizes)
        for src_index, dst_index, span in ranges
    ]
    return blocks, len(src)


def transfer_qwen_state(manager, req, kind, peer, src_indices, dst_indices,
                        src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes):
    blocks, slots = qwen_state_blocks(manager, kind, peer, src_indices, dst_indices,
                                     src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes)
    begin = time.perf_counter()
    for start in range(0, len(blocks), 256):
        rc = manager._transfer_data(req.mooncake_session_id, blocks[start:start + 256], req.room, kind.name.lower())
        if rc:
            return rc
    log.info("QWEN_PD_STATE room=%d kind=%s slots=%d bytes=%d rdma_ms=%.3f",
             req.room, kind.value, slots, sum(block[2] for block in blocks),
             (time.perf_counter() - begin) * 1e3)
    return 0
