"""Correctness-only registration of missing PLE and QSA RAW states."""
import logging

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

    log.info("RAW_COMPAT_REGISTER main_buffers=%d qsa_layers=%d components=%s", len(kv_pool.get_contiguous_buf_infos()[0]),len(kv_pool.qsa_compressed_k_buffer_pool),[(str(k),len(v),sum(n)) for k,v,n in zip(kv_args.state_types,kv_args.state_data_ptrs,kv_args.state_item_lens)])
