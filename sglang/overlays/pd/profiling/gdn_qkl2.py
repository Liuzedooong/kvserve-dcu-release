"""Split the packed GDN convolution output and normalize Q/K in one launch."""
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill

_verified = {}


@triton.jit
def _split_l2(X, Q, K, V, N: tl.constexpr, ST: tl.constexpr, SD: tl.constexpr,
              VP: tl.constexpr, NP: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
              MUL_RSQRT: tl.constexpr):
    p = tl.program_id(0)
    if p < VP:
        i = p * BLOCK + tl.arange(0, BLOCK)
        token_v = i // 3072
        c = i % 3072
        value_v = tl.load(X + token_v * ST + (c + 2048) * SD, token_v < N, other=0)
        tl.store(V + i, value_v, token_v < N)
    else:
        local = p - VP
        is_key = local >= NP
        r = (local % NP) * ROWS + tl.arange(0, ROWS)
        token = r // 8
        head = r % 8
        dim = tl.arange(0, 128)
        ptr = X + token[:, None]*ST + (head[:, None]*128 + is_key*1024 + dim[None,:])*SD
        value = tl.load(ptr, token[:, None]<N, other=0).to(tl.float32)
        squares = tl.sum(value*value, axis=1)
        if MUL_RSQRT:
            out = value*tl.rsqrt(squares+1e-6)[:, None]
        else:
            out = value/tl.sqrt(squares+1e-6)[:, None]
        if is_key:
            tl.store(K + r[:,None]*128 + dim[None,:], out, token[:,None]<N)
        else:
            tl.store(Q + r[:,None]*128 + dim[None,:], out, token[:,None]<N)


def fused(x, block=2048, rows=16, warps=4, mul=False):
    n=x.size(0)
    q=torch.empty((1,n,8,128),dtype=x.dtype,device=x.device)
    k=torch.empty_like(q)
    v=torch.empty((1,n,24,128),dtype=x.dtype,device=x.device)
    vp,np=triton.cdiv(n*3072,block),triton.cdiv(n*8,rows)
    _split_l2[(vp+2*np,)](x,q,k,v,n,x.stride(0),x.stride(1),vp,np,block,rows,mul,num_warps=warps)
    return q,k,v


def reference(x):
    q,k,v=fused_qkv_split_gdn_prefill(x,8,8,24,128,128,128)
    return l2norm_fwd(q),l2norm_fwd(k),v


def validate(output, wanted):
    exact_v=bool(torch.equal(output[2],wanted[2]))
    stats=[]
    for got,ref in zip(output[:2],wanted[:2],strict=True):
        a,b=got.float(),ref.float()
        err=a-b
        rr=float(err.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12))
        peak=float(err.abs().amax())
        stats.append([rr,peak])
    accepted=exact_v and all(rr <= 5e-5 and peak <= 0.00390625 for rr,peak in stats)
    return accepted, exact_v, stats


def validated(x, plan, run_tokens):
    key=(run_tokens,x.shape[0],x.stride())
    if _verified.get(key) is False:
        return None
    out=fused(x,*plan)
    if key not in _verified:
        okay, exact_v, stats=validate(out,reference(x))
        _verified[key]=okay
        rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        print(f"QWEN_GDN_QKL2_CHECK rank={rank} length={run_tokens} rows={x.size(0)} strides={x.stride()} accepted={int(okay)} v_exact={int(exact_v)} qk_rel_rms_and_max={stats}",flush=True)
        if not okay:
            return None
    return out
