from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "sparse_attn_gfx936.py").read_text()
start = source.index("def _sparse_gqa_prefill(")
end = source.index("def _sparse_gqa_chunk_prefill(")
prefill = source[start:end]
prefill = prefill.replace("    KV_IS_FP8: tl.constexpr,", """    KV_IS_FP8: tl.constexpr,
    CACHE_KV: tl.constexpr,
    REVERSE_QUERY_GROUP: tl.constexpr,""", 1)
prefill = prefill.replace("    query_relative = tl.program_id(0).to(tl.int64)", """    query_relative = tl.program_id(0).to(tl.int64)
    if REVERSE_QUERY_GROUP:
        group_start = query_relative // 128 * 128
        group_end = tl.minimum(group_start + 128, seq_end - seq_start)
        query_relative = group_start + group_end - 1 - query_relative""", 1)
marker = "            mask=valid"
for pattern in ("mask=valid[None, :],\n            other=0.0,", "mask=valid[:, None],\n            other=0.0,"):
    assert prefill.count(pattern) == 1
    prefill = prefill.replace(pattern, pattern + "\n            cache_modifier=CACHE_KV,")
prefill = prefill.replace("    v_scale: Optional[float] = None,\n):", """    v_scale: Optional[float] = None,
    *,
    _tune: tuple = (),
):""", 1)
marker = "    out = torch.empty_like(q)"
assert prefill.count(marker) == 1
prefill = prefill.replace(marker, """    options = {}
    cache_kv = ""
    reverse = False
    if _tune:
        block_n, warps, stages, matrix_dim, kpack, cache_kv, reverse = _tune
        options.update(matrix_instr_nonkdim=matrix_dim, kpack=kpack)
    elif (
        device_arch == "gfx936" and not kv_is_fp8 and head_dim == 256
        and group_size == 12 and max_seqlen_k == 16384 and indices.shape[-1] == 2051
    ):
        block_n, warps, stages, matrix_dim, kpack, cache_kv, reverse = (16, 1, 1, 0, 1, "", False)
        options.update(matrix_instr_nonkdim=matrix_dim, kpack=kpack)
    out = torch.empty_like(q)""")
prefill = prefill.replace("        KV_IS_FP8=kv_is_fp8,\n        num_warps=warps,\n        num_stages=stages,", """        KV_IS_FP8=kv_is_fp8,
        CACHE_KV=cache_kv,
        REVERSE_QUERY_GROUP=reverse,
        num_warps=warps,
        num_stages=stages,
        **options,""", 1)
(root / "sparse_attn_candidate.py").write_text(source[:start] + prefill + source[end:])
