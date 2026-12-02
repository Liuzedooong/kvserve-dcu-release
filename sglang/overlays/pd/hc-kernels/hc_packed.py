import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def pack_down_weight(down, inject, padded_rows):
    packed = down.new_zeros(padded_rows, down.size(1))
    packed[:down.size(0)].copy_(down)
    packed[down.size(0):down.size(0) + inject.size(0)].copy_(inject)
    return packed


@torch.compile
def mix_from_projection(x, proj, up, branches, width):
    lowrank = up.shape[1]
    lhs = proj[:, :lowrank].to(x.dtype)
    lhs = F.silu(lhs / branches)
    gate = F.linear(lhs, up).sigmoid().view(-1, branches, width)
    return (gate * x.view(-1, branches, width)).mean(dim=1)


def packed_mix(x, packed, up, branches, width, accum_fp32):
    if accum_fp32:
        proj = torch.mm(x, packed.T, out_dtype=torch.float32)
    else:
        proj = F.linear(x, packed)
    return mix_from_projection(x, proj, up, branches, width), proj


@triton.jit
def _apply_hc_gate(
    base, update, projection, result,
    width: tl.constexpr, branches: tl.constexpr, lowrank: tl.constexpr,
    stride: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    idx = tl.program_id(2) * block + tl.arange(0, block)
    gate = tl.load(projection + row * stride + lowrank + branch).to(tl.float32)
    multiplier = 2.0 * tl.sigmoid(gate / branches)
    delta = tl.load(update + row * width + idx, idx < width, 0).to(tl.float32)
    offset = (row * branches + branch) * width + idx
    old = tl.load(base + offset, idx < width, 0).to(tl.float32)
    tl.store(result + offset, old + multiplier * delta, idx < width)


def apply_packed_gate(update, base, proj, branches, width, lowrank, block=512):
    result = torch.empty_like(base)
    _apply_hc_gate[(base.shape[0], branches, triton.cdiv(width, block))](
        base, update, proj, result, width, branches, lowrank, proj.stride(0), block,
        num_warps=4 if block >= 512 else 2,
    )
    return result
