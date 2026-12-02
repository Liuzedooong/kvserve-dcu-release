import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _update_and_rms(y, residual, scores, combined, inv_rms,
                    eps: tl.constexpr, score_stride: tl.constexpr):
    branch_row = tl.program_id(0)
    col = tl.arange(0, 4096)
    valid = col < 2560
    gate = tl.load(scores + branch_row // 4 * score_stride + 320 + branch_row % 4).to(tl.float32)
    update = tl.load(y + branch_row // 4 * 2560 + col, valid, 0).to(tl.float32)
    previous = tl.load(residual + branch_row * 2560 + col, valid, 0).to(tl.float32)
    current = tl.fma(update, 2.0 * tl.sigmoid(gate * .25), previous).to(tl.bfloat16)
    x = current.to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 2560.0) + eps)
    tl.store(combined + branch_row * 2560 + col, current, valid)
    tl.store(inv_rms + branch_row, scale)


def update_and_rms(y, residual, scores, eps):
    count = residual.size(0)
    combined = torch.empty_like(residual)
    inv_rms = torch.empty((count, 4), device=residual.device, dtype=torch.float32)
    _update_and_rms[(count * 4,)](
        y, residual, scores, combined, inv_rms, eps, scores.stride(0),
        num_warps=4, enable_fp_fusion=False,
    )
    return combined, inv_rms


@triton.jit
def _project_recomputed(residual, inv_rms, norm, weight, out,
                        rows: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr,
                        bk: tl.constexpr, split: tl.constexpr):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    lane = tl.arange(0, bk)
    partition = tl.program_id(2)
    acc = tl.full((bm, bn), 0.0, tl.float32)
    for blk in range(10240 // (bk * split)):
        col = partition * (10240 // split) + blk * bk + lane
        x = tl.load(residual + m[:, None] * 10240 + col[None, :])
        scale = tl.load(inv_rms + m[:, None] * 4 + col[None, :] // 2560)
        weights = tl.load(norm + col).to(tl.float32)
        value = (x.to(tl.float32) * scale * (1.0 + weights[None, :])).to(tl.bfloat16)
        w = tl.load(weight + n[None, :] * 10240 + col[:, None], n[None, :] < 352, 0)
        acc = tl.dot(value, w, acc)
    target = out + (partition * rows + m[:, None]) * 352 + n[None, :]
    tl.store(target, acc, n[None, :] < 352)


@triton.jit
def _reduce_split(parts, out, count: tl.constexpr, split: tl.constexpr, block: tl.constexpr):
    cols = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.full((block,), 0.0, tl.float32)
    for chunk in tl.static_range(split):
        values += tl.load(parts + cols + chunk * count, cols < count, 0)
    tl.store(out + cols, values, cols < count)


def project_recomputed(residual, inv_rms, norm, weight, config):
    bm, bn, bk, warps, stages, split, pack = config
    rows = residual.size(0)
    out = residual.new_empty((rows, 352))
    target = out if split == 1 else torch.empty((split, rows, 352), device=residual.device, dtype=torch.float32)
    _project_recomputed[(rows // bm, triton.cdiv(352, bn), split)](
        residual, inv_rms, norm, weight, target, rows, bm, bn, bk, split,
        num_warps=warps, num_stages=stages, kpack=pack, enable_fp_fusion=False,
    )
    if split != 1:
        _reduce_split[(triton.cdiv(out.numel(), 512),)](target, out, out.numel(), split, 512)
    return out


@triton.jit
def _multiply_gate(x, norm, inv, gate, idx, row, k: tl.constexpr, recompute: tl.constexpr):
    offset = row * 10240 + idx + k * 2560
    value = tl.load(x + offset)
    score = tl.load(gate + offset)
    if recompute:
        weight = tl.load(norm + idx + k * 2560).to(tl.float32)
        scale = tl.load(inv + row * 4 + k)
        value = (value.to(tl.float32) * scale * (1.0 + weight)).to(tl.bfloat16)
    return value.to(tl.float32) * tl.sigmoid(score.to(tl.float32))


@triton.jit
def _weighted(x, norm, inv, gate, out, block: tl.constexpr, recompute: tl.constexpr):
    cols = tl.program_id(0) * block + tl.arange(0, block)
    k = cols % 2560
    row = cols // 2560
    a = _multiply_gate(x, norm, inv, gate, k, row, 0, recompute)
    b = _multiply_gate(x, norm, inv, gate, k, row, 1, recompute)
    c = _multiply_gate(x, norm, inv, gate, k, row, 2, recompute)
    d = _multiply_gate(x, norm, inv, gate, k, row, 3, recompute)
    tl.store(out + cols, (((a + b) + c) + d) * 0.25)


@torch.compile
def _gate_logits(projection, w_up):
    return F.linear(F.silu(projection[:, :320] * .25), w_up)


def weighted(residual, inv_rms, norm, gates, out, recompute):
    _weighted[(out.numel() // 4096,)](
        residual, norm, inv_rms, gates, out, 4096, recompute,
        num_warps=8, enable_fp_fusion=True,
    )
    return out


def mix_recomputed(residual, inv_rms, norm, w_down, w_up, config):
    projection = project_recomputed(residual, inv_rms, norm, w_down, config)
    out = residual.new_empty((residual.size(0), 2560))
    return weighted(residual, inv_rms, norm, _gate_logits(projection, w_up), out, True), projection


@triton.jit
def _make_panel(residual, inv_rms, norm, out, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    col = idx % 10240
    row = idx // 10240
    x = tl.load(residual + idx).to(tl.float32)
    inv = tl.load(inv_rms + row * 4 + col // 2560)
    w = tl.load(norm + col).to(tl.float32)
    tl.store(out + idx, x * inv * (1.0 + w))


def mix_panel(residual, inv_rms, norm, w_down, w_up, panel_rows):
    rows = residual.size(0)
    out = residual.new_empty((rows, 2560))
    projection = residual.new_empty((rows, 352))
    panel = residual.new_empty((panel_rows, 10240))
    for start in range(0, rows, panel_rows):
        section = slice(start, start + panel_rows)
        _make_panel[(panel.numel() // 2048,)](
            residual[section], inv_rms[section], norm, panel, 2048,
            num_warps=4, enable_fp_fusion=False,
        )
        torch.mm(panel, w_down.T, out=projection[section])
        gates = _gate_logits(projection[section], w_up)
        weighted(panel, inv_rms, norm, gates, out[section], False)
    return out, projection

