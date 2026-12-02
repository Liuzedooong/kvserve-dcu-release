"""Validated sparse GQA operators migrated from the QSA reference branch."""

from typing import Optional

import torch
import triton
import triton.language as tl

_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if dtype is not None
)


def is_fp8_kv_dtype(dtype: torch.dtype) -> bool:
    return dtype in _FP8_DTYPES


def _validate_sparse_gqa_dtypes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    """Return whether K/V are FP8 after validating the QSA compute contract."""

    if k.dtype != v.dtype:
        raise ValueError(f"QSA K/V dtypes must match, got {k.dtype} and {v.dtype}")
    is_fp8 = is_fp8_kv_dtype(k.dtype)
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"QSA expects BF16/FP16 queries, got {q.dtype}")
    if not is_fp8 and k.dtype != q.dtype:
        raise ValueError(
            f"QSA K/V must match query dtype {q.dtype} or use FP8, got {k.dtype}"
        )
    return is_fp8


def _unit_scale(scale: Optional[float]) -> float:
    return 1.0 if scale is None else float(scale)


_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


def _get_best_config(total_q: int):
    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
    CACHE_KV: tl.constexpr,
    REVERSE_QUERY_GROUP: tl.constexpr,
    QUERY_OFFSET: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64) + QUERY_OFFSET
    if REVERSE_QUERY_GROUP:
        group_start = query_relative // 128 * 128
        group_end = tl.minimum(group_start + 128, seq_end - seq_start)
        query_relative = group_start + group_end - 1 - query_relative
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
            cache_modifier=CACHE_KV,
        )
        if KV_IS_FP8:
            # Triton does not support the BF16/FP16 x FP8 dot used by QSA.
            # Widen cached K/V on load; bandwidth remains FP8 while MMA stays
            # in the model dtype. Per-layer scales reconstruct calibrated KV.
            keys = keys.to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
            cache_modifier=CACHE_KV,
        )
        if KV_IS_FP8:
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys)
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def launch_sparse_tail(
    q,
    k,
    v,
    max_seqlen_k,
    indices,
    cu_seqlens,
    scale,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    _tune: tuple = (),
    query_offset: int = 0,
    output: Optional[torch.Tensor] = None,
):
    kv_is_fp8 = _validate_sparse_gqa_dtypes(q, k, v)
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    device_arch = getattr(
        torch.cuda.get_device_properties(q.device), "gcnArchName", ""
    ).split(":", 1)[0]
    if (
        device_arch == "gfx936"
        and head_dim == 256
        and not kv_is_fp8
        and block_n == 64
        and stages == 2
    ):
        # The non-chunked prefill path has the same gfx936 LDS requirement as
        # chunk prefill, so apply the same measured size-dependent fallback.
        if total_q <= 64:
            stages = 1
        else:
            block_n = 32
    if (
        device_arch == "gfx936"
        and not kv_is_fp8
        and head_dim == 256
        and group_size == 12
        and max_seqlen_k == 16384
        and indices.shape[-1] == 2051
    ):
        # HCU one-stage path for Qwen TP2 full 16K prefill.
        block_n, warps, stages = 16, 1, 1
    options = {}
    cache_kv = ""
    reverse = False
    if (
        not _tune and device_arch == "gfx936" and not kv_is_fp8
        and head_dim == 256 and group_size == 12 and max_seqlen_k == 4096
        and indices.shape[-1] == 2051
    ):
        _tune = (16, 1, 1, 0, 2, '', False)
    if _tune:
        block_n, warps, stages, matrix_dim, kpack, cache_kv, reverse = _tune
        options.update(matrix_instr_nonkdim=matrix_dim, kpack=kpack)
    elif (
        device_arch == "gfx936" and not kv_is_fp8 and head_dim == 256
        and group_size == 12 and max_seqlen_k == 16384 and indices.shape[-1] == 2051
    ):
        block_n, warps, stages, matrix_dim, kpack, cache_kv, reverse = (16, 1, 1, 0, 1, "", False)
        options.update(matrix_instr_nonkdim=matrix_dim, kpack=kpack)
    out = torch.empty_like(q) if output is None else output
    _sparse_gqa_prefill[(max_seqlen_k-query_offset, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        _unit_scale(k_scale),
        _unit_scale(v_scale),
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_IS_FP8=kv_is_fp8,
        CACHE_KV=cache_kv,
        REVERSE_QUERY_GROUP=reverse,
        QUERY_OFFSET=query_offset,
        num_warps=warps,
        num_stages=stages,
        **options,
    )
    return out


import logging
import statistics
import sys

from sglang.srt.layers.attention.qsa import sparse_attn as _live_sparse

logger = logging.getLogger(__name__)
_LIVE_NAME = "sparse_gqa_fwd_interface_triton"
_original = getattr(_live_sparse, _LIVE_NAME)
_slots = []
_chosen = {}
_tail_chosen = {}


@triton.jit
def _dense_gqa_prefix(
    Q, K, V, Out, qrow: tl.constexpr, qhead: tl.constexpr,
    krow: tl.constexpr, vrow: tl.constexpr, orow: tl.constexpr,
    ohead: tl.constexpr, SCALE: tl.constexpr, TILE_Q: tl.constexpr,
    BLOCK_N: tl.constexpr, SEQ_LEN: tl.constexpr,
):
    batch = tl.program_id(1)
    first = tl.program_id(0) * TILE_Q
    row = tl.arange(0, TILE_Q * 16)
    dim = tl.arange(0, 256)
    pos = first + row // 16
    head = row % 16
    token = batch * SEQ_LEN + pos
    q = tl.load(Q + token[:, None] * qrow + head[:, None] * qhead + dim[None, :],
                head[:, None] < 12, 0)
    q = (q * SCALE * 1.4426950408).to(q.dtype)
    cols = tl.arange(0, BLOCK_N)
    max_value = tl.full((TILE_Q * 16,), float("-inf"), tl.float32)
    normalizer = tl.full((TILE_Q * 16,), 0.0, tl.float32)
    acc = tl.full((TILE_Q * 16, 256), 0.0, tl.float32)
    for off in range(0, tl.cdiv(first + TILE_Q, BLOCK_N) * BLOCK_N, BLOCK_N):
        kpos = off + cols
        k = tl.load(K + (batch * SEQ_LEN + kpos[None, :]) * krow + dim[:, None])
        v = tl.load(V + (batch * SEQ_LEN + kpos[:, None]) * vrow + dim[None, :])
        scores = tl.dot(q, k)
        scores = tl.where(kpos[None, :] <= pos[:, None], scores, float("-inf"))
        high = tl.maximum(max_value, tl.max(scores, 1))
        prob = tl.math.exp2(scores-high[:, None])
        frac = tl.math.exp2(max_value-high)
        normalizer = normalizer * frac + tl.sum(prob, 1)
        acc = tl.dot(prob.to(v.dtype), v, acc * frac[:, None])
        max_value = high
    tl.store(Out + token[:, None] * orow + head[:, None] * ohead + dim[None, :],
             acc/normalizer[:, None], head[:, None]<12)


def qualified(q,k,v,limit,indices,cu):
    return (
        limit in (4096,8192,20480) and q.ndim==3 and q.shape[1:]==(12,256)
        and q.shape[0] == (cu.numel()-1)*limit
        and k.shape == v.shape == (q.shape[0],1,256)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and indices.ndim == 2 and indices.shape == (q.shape[0],2051)
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    )


def mixed(args, tile, tail=()):
    q,k,v,limit,indices,cu,scale,k_scale,v_scale=args
    extent,tile_q,tile_n,warps,stages=tile
    out=torch.empty_like(q)
    _dense_gqa_prefix[(extent//tile_q,cu.numel()-1)](
        q,k,v,out,q.stride(0),q.stride(1),k.stride(0),v.stride(0),
        out.stride(0),out.stride(1),scale,tile_q,tile_n,limit,
        num_warps=warps,num_stages=stages,kpack=2,
    )
    return launch_sparse_tail(*args,_tune=tail,query_offset=extent, output=out)


def dense_index_extent(indices, limit):
    # Validate the contiguous causal prefix in the actual model indexer output.
    rows=torch.arange(2048,device=indices.device,dtype=indices.dtype)[:,None]
    cols=torch.arange(2051,device=indices.device,dtype=indices.dtype)[None,:]
    canonical=torch.where(cols<=rows,cols,-1)
    test=indices.view(-1,limit,2051)[:,:2048]
    exact=(test == canonical)
    if bool(exact.all()):
        return 2048
    if bool(exact[:,:1024].all()):
        return 1024
    # Selection order is immaterial for the mathematical attention set.
    sorted_actual=torch.sort(test,dim=-1).values
    sorted_canonical=torch.sort(canonical,dim=-1).values
    same=(sorted_actual==sorted_canonical)
    if bool(same.all()):
        return 2048
    if bool(same[:,:1024].all()):
        return 1024
    return 0


def time_choice(fn):
    fn()
    samples=[]
    for _ in range(5):
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def select(args):
    q=args[0]
    limit=args[3]
    extent=dense_index_extent(args[4],limit)
    if not extent:
        logger.warning("KV_PREFILL_QSA_SKIP rows=%d: early QSA indices do not equal causal prefix",q.size(0))
        return None
    ref=_original(*args)
    stock=time_choice(lambda:_original(*args))
    choices=[(extent,*x) for x in ((1,16,1,1),(2,16,2,1),(2,16,4,1),(4,16,4,1),
                                     (4,16,8,1),(2,32,2,1),(4,32,4,1),(4,64,4,1))]
    winner=None
    best=stock
    observations=[]
    for opt in choices:
        try:
            value=mixed(args,opt)
            actual=value.view(-1,limit,12,256)
            expected=ref.view_as(actual)
            if not torch.equal(actual[:,extent:],expected[:,extent:]):
                raise ValueError("sparse suffix changed")
            prefix=actual[:,:extent].float()
            reference=expected[:,:extent].float()
            err=prefix-reference
            if not bool(torch.isfinite(prefix).all()):
                raise ValueError("non-finite dense prefix")
            max_abs=float(err.abs().amax())
            rel_rms=float(err.square().mean().sqrt()/reference.square().mean().sqrt())
            if rel_rms > torch.finfo(q.dtype).eps:
                raise ValueError(f"prefix relative RMS error {rel_rms:.6f}")
            elapsed=time_choice(lambda:mixed(args,opt))
            observations.append((opt,round(elapsed,4),max_abs,rel_rms))
            if elapsed<best:
                winner,best=opt,elapsed
        except (AssertionError,RuntimeError,ValueError) as exc:
            logger.info("KV_PREFILL_QSA_TILE_FAIL rows=%d tile=%s error=%s",q.size(0),opt,str(exc)[:260])
    logger.info("KV_PREFILL_QSA_MEASURE length=%d rows=%d full_ms=%.4f hybrid_ms=%.4f tile=%s options=%s",
                limit,q.size(0),stock,best,winner,observations)
    return winner


_TAIL_CHOICES = (
    (16,1,1,0,1,"",False), (16,1,1,0,2,"",True),
    (16,1,1,0,2,".ca",False), (16,1,1,0,2,".cg",False),
    (16,1,1,0,2,".cg",True), (16,1,1,16,2,".ca",True),
    (16,1,1,16,2,"",True), (16,1,1,16,2,".cg",False),
    (16,2,1,0,2,"",True), (32,1,1,0,2,".ca",True),
    (32,2,1,0,2,"",True), (32,2,1,16,2,".cg",False),
    (32,4,1,0,2,"",False), (64,4,1,0,2,".ca",False),
)


def pick_tail(args,tile):
    q,_,_,limit,*_=args
    reference=mixed(args,tile).view(-1,limit,12,256)
    reference=reference[:,tile[0]:].float()
    baseline=time_choice(lambda:mixed(args,tile))
    best=baseline
    winner=()
    stats=[]
    for config in _TAIL_CHOICES:
        try:
            candidate=mixed(args,tile,config).view(-1,limit,12,256)[:,tile[0]:].float()
            error=candidate-reference
            abs_max=float(error.abs().amax())
            rel_rms=float(error.square().mean().sqrt()/reference.square().mean().sqrt())
            if not bool(torch.isfinite(candidate).all()) or rel_rms>torch.finfo(q.dtype).eps or abs_max>0.0625:
                logger.info("QWEN_QSA_TAIL_REJECT rows=%d config=%s max_abs=%g rel_rms=%g",
                            q.size(0),config,abs_max,rel_rms)
                continue
            elapsed=time_choice(lambda:mixed(args,tile,config))
            stats.append((config,round(elapsed,5),abs_max,rel_rms))
            if elapsed<best:
                best,winner=elapsed,config
        except (AssertionError,RuntimeError,ValueError) as exc:
            logger.info("QWEN_QSA_TAIL_UNAVAILABLE rows=%d config=%s error=%s",q.size(0),config,str(exc)[:240])
    if best>0.99*baseline:
        best,winner=baseline,()
    logger.info("QWEN_QSA_TAIL_MEASURE rows=%d baseline_ms=%.5f selected_ms=%.5f selected=%r options=%r",
                q.size(0),baseline,best,winner,stats)
    return winner


def prefill_candidate(q,k,v,max_seqlen_k,indices,cu_seqlens,scale,k_scale=None,v_scale=None,**kwargs):
    args=(q,k,v,max_seqlen_k,indices,cu_seqlens,scale,k_scale,v_scale)
    if kwargs or not qualified(q,k,v,max_seqlen_k,indices,cu_seqlens):
        return _original(*args,**kwargs)
    key=(max_seqlen_k,q.size(0))
    if key not in _chosen:
        _chosen[key]=select(args)
    tile=_chosen[key]
    if not tile:
        return _original(*args)
    from qwen_kv_ready import qsa_tail_active

    if max_seqlen_k==4096 and qsa_tail_active():
        if key not in _tail_chosen:
            _tail_chosen[key]=pick_tail(args,tile)
        return mixed(args,tile,_tail_chosen[key])
    return mixed(args,tile)


def toggle(active):
    if not _slots:
        for name,module in list(sys.modules.items()):
            if not name.startswith("sglang.srt.layers.attention") or module is None:
                continue
            if vars(module).get(_LIVE_NAME) is _original:
                _slots.append(module)
        if not _slots or _live_sparse not in _slots:
            raise RuntimeError("QSA Prefill function slots were not discovered")
    for module in _slots:
        setattr(module,_LIVE_NAME,prefill_candidate if active else _original)
    logger.info("KV_PREFILL_QSA_TOGGLE active=%d modules=%s",active,[m.__name__ for m in _slots])

