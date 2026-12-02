import torch
import triton
import triton.language as tl


@triton.jit
def _gated_add_norm(block_out, residual, scores, weight, combined, normalized,
                    EPS: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    rc = tl.program_id(0)
    chan = tl.arange(0, BLOCK)
    inbounds = chan < 2560
    gate = 2.0 * tl.sigmoid(tl.load(scores + rc // 4 * STRIDE + 320 + rc % 4).to(tl.float32) * 0.25)
    y = tl.load(block_out + rc // 4 * 2560 + chan, inbounds, 0).to(tl.float32)
    r = tl.load(residual + rc * 2560 + chan, inbounds, 0).to(tl.float32)
    next_residual = tl.fma(y, gate, r).to(tl.bfloat16)
    values = next_residual.to(tl.float32)
    rms = tl.rsqrt(tl.sum(values * values, axis=0) * (1.0 / 2560.0) + EPS)
    w = tl.load(weight + rc % 4 * 2560 + chan, inbounds, 0).to(tl.float32)
    tl.store(combined + rc * 2560 + chan, next_residual, inbounds)
    tl.store(normalized + rc * 2560 + chan, values * rms * (1.0 + w), inbounds)


def fuse_gate_and_rms(out, residual, scores, weight, eps, warps):
    r, n = torch.empty_like(residual), torch.empty_like(residual)
    _gated_add_norm[(residual.shape[0] * 4,)](
        out, residual, scores, weight, r, n, eps, scores.stride(0), 4096,
        num_warps=warps, enable_fp_fusion=False,
    )
    return r, n
