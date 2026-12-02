from collections import Counter
import json
import weakref

import triton

from .._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8 as _stock_kernel

_active = False
_silu_active = False
_audit = False
_shapes = Counter()
_recent = {}
_reused = Counter()
_verified = {}
_PLANS = {(16384, 2560):4, (32768, 2560):2,
          (16384, 1280):2, (16384, 768):1, (16384, 1024):4, (16384, 512):2}


def begin(active, audit, silu=False):
    global _active, _audit, _silu_active
    _silu_active = silu
    if _active != active or _audit != audit:
        print(f"QWEN_PREFILL_ACTINT8 active={int(active)} audit={int(audit)}", flush=True)
    _active, _audit = active, audit
    if audit:
        _shapes.clear()
        _reused.clear()
        _recent.clear()


def end():
    if _audit:
        print("QWEN_PREFILL_ACTINT8_SHAPES " + json.dumps({
            "counts":dict(_shapes), "same_live_tensor_calls":dict(_reused),
        }), flush=True)


def dispatch(x, stock, torch):
    if not (_active or _audit):
        return stock(x)
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return stock(x)
    m, n = x.shape
    if _audit:
        key=f"{m}x{n}"
        _shapes[key] += 1
        old = _recent.get(id(x))
        if old is not None and old() is x:
            _reused[key] += 1
        _recent[id(x)] = weakref.ref(x)
        with torch.profiler.record_function(f"QWEN_ACTINT8 {key}"):
            return stock(x)
    warps = _PLANS.get((m,n))
    if warps is None or _verified.get((m,n)) is False:
        return stock(x)
    q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((m,1),dtype=torch.float32,device=x.device)
    _stock_kernel[(m,)](x,q,scales,n,n,n,BLOCK=triton.next_power_of_2(n),num_warps=warps,num_stages=1)
    if (m,n) not in _verified:
        ref_q,ref_s = stock(x)
        ok=bool(torch.equal(q,ref_q) and torch.equal(scales,ref_s))
        _verified[m,n]=ok
        print(f"QWEN_PREFILL_ACTINT8_CHECK m={m} n={n} warps={warps} accepted={int(ok)}",flush=True)
        if not ok:
            return ref_q,ref_s
    return q,scales


def silu_enabled():
    return _silu_active
