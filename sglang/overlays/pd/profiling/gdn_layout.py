"""Layout candidates for the 16K and 32K TP2 Qwen prefill batches."""
import time
import weakref

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkvzba_split_reshape_cat_contiguous as stock,
)

_plan = None
_verified = {}
_output_verified = {}
_last_geometry = (None, False)


@triton.jit(do_not_specialize=["M"])
def _pack_qkvz(X, Q, Z, M, COPY_Q: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = i // 8192
    c = i % 8192
    z = c >= 5120
    active = (r < M) & (z | COPY_Q)
    x = tl.load(X + i, active, other=0)
    if COPY_Q:
        tl.store(Q + r * 5120 + c, x, active & ~z)
    tl.store(Z + r * 3072 + c - 5120, x, active & z)


@triton.jit(do_not_specialize=["M"])
def _copy_z(X, Z, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = i // 3072
    c = i % 3072
    x = tl.load(X + r * 8192 + 5120 + c, r < M, other=0)
    tl.store(Z + i, x, r < M)


@triton.jit(do_not_specialize=["M"])
def _pack_ba(X, B, A, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = i // 24
    c = i % 24
    b = tl.load(X + r * 48 + c, r < M, other=0)
    a = tl.load(X + r * 48 + c + 24, r < M, other=0)
    tl.store(B + i, b, r < M)
    tl.store(A + i, a, r < M)


def pack(x, ba, view, block, warps):
    m = x.size(0)
    z = torch.empty((m, 24, 128), device=x.device, dtype=x.dtype)
    b = torch.empty((m, 24), device=ba.device, dtype=ba.dtype)
    a = torch.empty_like(b)
    if view:
        q = x[:, :5120]
        _copy_z[(triton.cdiv(m*3072, block),)](x,z,m,block,num_warps=warps)
    else:
        q = torch.empty((m, 5120), device=x.device, dtype=x.dtype)
        _pack_qkvz[(triton.cdiv(m*8192, block),)](x,q,z,m,True,block,num_warps=warps)
    _pack_ba[(triton.cdiv(m*24, 512),)](ba,b,a,m,512,num_warps=4)
    return q,z,b,a


def begin(plan):
    global _plan
    if plan != _plan:
        print(f"QWEN_GDN_LAYOUT plan={plan}", flush=True)
    _plan=plan


def apply(x, ba, nhq, nhv, dhq, dhv):
    standard=(x,ba,nhq,nhv,dhq,dhv)
    if (not _plan or (nhq,nhv,dhq,dhv)!=(8,24,128,128)
            or x.ndim!=2 or x.size(1)!=8192 or not x.is_contiguous()
            or ba.shape!=(x.size(0),48) or not ba.is_contiguous()
            or x.dtype!=torch.bfloat16 or ba.dtype!=torch.bfloat16):
        return stock(*standard)
    opt=_plan.get(str(x.size(0)),_plan.get("default"))
    key=(x.size(0),tuple(opt or ()))
    if not opt or _verified.get(key) is False:
        return stock(*standard)
    first = key not in _verified
    started = time.perf_counter() if first else 0
    got=pack(x,ba,*opt)
    packed = time.perf_counter() if first else 0
    if key not in _verified:
        want=stock(*standard)
        ok=all(torch.equal(a,b) for a,b in zip(got,want,strict=True))
        _verified[key]=ok
        print(f"QWEN_GDN_LAYOUT_TIMING rows={x.size(0)} "
              f"pack_ms={(packed-started)*1000:.3f} "
              f"check_ms={(time.perf_counter()-packed)*1000:.3f}", flush=True)
        print(f"QWEN_GDN_LAYOUT_CHECK rows={x.size(0)} plan={opt} exact={int(ok)}",flush=True)
        if not ok:
            return want
    return got


def _covered(cu, tokens, device):
    global _last_geometry
    previous, result = _last_geometry
    if previous is not None and previous() is cu:
        return result
    batches=cu.numel()-1
    unit=tokens//batches if batches else 0
    result=False
    if unit in (4096,8192,20480) and tokens==unit*batches:
        expected=torch.arange(0,tokens+1,unit,dtype=cu.dtype,device=device)
        result=bool(torch.equal(cu,expected))
    _last_geometry=(weakref.ref(cu),result)
    return result


def apply_output(q, k, v, h, g=None, scale=None, cu_seqlens=None, chunk_size=64):
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
    args=(q,k,v,h,g,scale,cu_seqlens,chunk_size)
    if (not _plan or cu_seqlens is None or chunk_size!=64 or q.ndim!=4
            or (str(q.size(1)) not in _plan and "default" not in _plan) or q.shape!=(1,q.size(1),8,128)
            or v.shape!=(1,q.size(1),24,128) or q.dtype!=torch.bfloat16
            or v.dtype!=torch.bfloat16 or _output_verified.get(q.size(1)) is False):
        return chunk_fwd_o(*args)
    tokens=q.size(1)
    if not _covered(cu_seqlens,tokens,q.device):
        return chunk_fwd_o(*args)
    from aiter.ops.triton.fla.sglang.chunk_o import launch_chunk_fwd_kernel_o
    from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
    indices=prepare_chunk_indices(cu_seqlens,64)
    if len(indices)!=tokens//64:
        return chunk_fwd_o(*args)
    output=torch.empty_like(v)
    scale=128**-.5 if scale is None else scale
    launch_chunk_fwd_kernel_o(q=q,k=k,v=v,h=h,g=g,o=output,cu_seqlens=cu_seqlens,
          chunk_indices=indices,scale=scale,T=tokens,H=24,Hg=8,K=128,V=128,BT=64,
          NT=len(indices),B=1,kernel_cfg=None)
    if tokens not in _output_verified:
        reference=chunk_fwd_o(*args)
        exact=bool(torch.equal(output,reference))
        _output_verified[tokens]=exact
        print(f"QWEN_GDN_LAYOUT_OUTPUT_CHECK rows={tokens} exact={int(exact)}",flush=True)
        if not exact:
            return reference
    return output


def install():
    from sglang.srt.models import qwen3_5
    from sglang.kernels.ops.attention.fla import chunk
    qwen3_5.fused_qkvzba_split_reshape_cat_contiguous = apply
    chunk.chunk_fwd_o = apply_output
