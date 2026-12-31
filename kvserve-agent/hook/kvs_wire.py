"""Fixed-width FP8 research codec. Explicit packets, no estimated entropy savings."""

import json
import math
from functools import lru_cache
from pathlib import Path

HIGH = json.loads(Path(__file__).with_name("mask.json").read_text())["high"]
KINDS = ("swa_k", "swa_v", "full_k", "full_v", "dsa")
HEADER = 16
WINDOW = 576
TAIL = 7168
# Header mode 0 stores groups of five base-3 digits, modes 1..4 store bitplanes.
TERNARY = 0


def payload(elements, bits):
    return (elements + 4) // 5 if bits == TERNARY else elements * bits // 8


def max_code(bits):
    return 2 if bits == TERNARY else (1 << bits) - 1


def check(ok, why):
    if not ok:
        raise ValueError(why)


def plan(r, lid, rank, kind):
    if kind == "dsa":
        return r["dsa"], "row"
    high = HIGH[lid]
    order = high + [i for i in range(4) if i not in high]
    if r["order"] == "rotate":
        order = [(lid // 4 + i) % 4 for i in range(4)]
    quota = r[kind]
    bits = 1 + quota // 4 + int(order.index(rank) < quota % 4)
    if r["family"] == "ternary" and bits == 2:
        bits = TERNARY
    return bits, ("row" if kind.endswith("_v") and r["v_axis"] == "row" else "channel")


def nbytes(n, width, bits, axis):
    groups = n if axis == "row" else math.ceil(n / 256) * width
    return HEADER + 4 * groups + payload(n * width, bits)


@lru_cache(65536)
def layout(length, sk, sv, fk, fv, dsa, v_axis, family):
    # Price each selected head, including base-3 padding at tensor boundaries.
    raw = wire = 0
    for n, layers, quota, axis in (
        (WINDOW, 69, sk, "channel"),
        (WINDOW, 69, sv, v_axis),
        (length, 23, fk, "channel"),
        (length, 23, fv, v_axis),
    ):
        raw += 4 * layers * n * 192
        if family == "ternary":
            wire += layers * (
                (4 - quota) * nbytes(n, 192, 1, axis)
                + quota * nbytes(n, 192, TERNARY, axis)
            )
        else:
            wire += layers * (4 * nbytes(n, 192, 1, axis) + n * 192 * quota // 8)
    raw += 4 * 23 * (length // 8) * 256
    wire += 4 * 23 * nbytes(length // 8, 256, dsa, "row")
    return raw, wire


def budget(r, length):
    check(length >= WINDOW and length % 64 == 0, "unaligned prefix")
    return layout(length, *(r[k] for k in KINDS), r["v_axis"], r["family"])


def ratios(raw, wire):
    # Keep an explicit uncompressed allowance for a partial BF16 region per head.
    reserve = 4 * 23 * TAIL
    return raw / wire, (raw + reserve) / (wire + reserve)


def encode(x, bits, axis, gain):
    import torch

    check(
        x.dtype == torch.uint8 and x.ndim == 2 and x.shape[1] in (192, 256),
        "FP8 byte matrix",
    )
    n, d = x.shape
    check(
        bits in (TERNARY, 1, 2, 3, 4)
        and axis in ("row", "channel")
        and n > 0
        and n % 8 == 0,
        "wire format",
    )
    z = x.contiguous().view(torch.float8_e4m3fn).float()
    # Partition channel statistics into equal sections when possible, keeping
    # the remainder as a shorter section without coding any padding.
    sections = (
        [z]
        if axis == "row"
        else [y for y in (z[: n // 256 * 256], z[n // 256 * 256 :]) if len(y)]
    )
    metadata = []
    codes = []
    for section in sections:
        y = section if axis == "row" else section.reshape(-1, min(len(section), 256), d)
        dim = -1 if axis == "row" else 1
        mu = y.mean(dim, keepdim=True)
        # Symmetric uniform codebook about the sample mean. For 1-bit codes
        # the optimal fixed split reconstruction uses mean absolute deviation.
        span = (y - mu).abs().mean(dim, keepdim=True) * (
            (1.53, 1.0, 2.0, 2.8, 3.6)[bits] * gain
        )
        stats = torch.stack([mu, span.clamp_min(1e-5)], dim=-1).to(torch.float16)
        metadata.append(stats.contiguous().view(torch.uint8).flatten())
        mu, span = stats.float().unbind(-1)
        q = (
            ((y - mu) / span + 1)
            .mul_((max_code(bits)) / 2)
            .round_()
            .clamp_(0, max_code(bits))
        )
        codes.append(q.to(torch.uint8).flatten())
    q = torch.cat(codes).reshape(-1, 8)
    planes = []
    if bits == TERNARY:
        trits = torch.nn.functional.pad(q.flatten(), (0, (-q.numel()) % 5)).view(-1, 5)
        packed = trits[:, 4]
        for j in (3, 2, 1, 0):
            packed = packed * 3 + trits[:, j]
        planes.append(packed)
    for bit in range(bits):
        v = (q >> bit) & 1
        for shift in (1, 2, 4):
            v = v[:, 0::2] | (v[:, 1::2] << shift)
        planes.append(v.flatten())
    h = torch.tensor(
        [0x3153564B, n, d, bits + 16 * (axis == "channel")],
        device=x.device,
        dtype=torch.int32,
    )
    packet = torch.cat([h.view(torch.uint8), *metadata, *planes])
    check(packet.numel() == nbytes(n, d, bits, axis), "packing length mismatch")
    return packet


def decode(packet):
    import torch

    check(
        packet.ndim == 1 and packet.dtype == torch.uint8 and packet.numel() >= HEADER,
        "short packet",
    )
    magic, n, d, flags = packet[:HEADER].view(torch.int32).tolist()
    bits = flags % 16
    check(
        magic == 0x3153564B
        and flags // 16 in (0, 1)
        and 0 <= bits <= 4
        and d in (192, 256)
        and n > 0
        and n % 8 == 0,
        "invalid header",
    )
    axis = "channel" if flags >= 16 else "row"
    check(packet.numel() == nbytes(n, d, bits, axis), "truncated payload")
    pos = packet.numel() - payload(n * d, bits)
    if bits == TERNARY:
        digits = packet[pos:].to(torch.int32)
        check(bool((digits < 243).all()), "invalid base-3 byte")
        q = torch.stack(
            [(digits // power) % 3 for power in (1, 3, 9, 27, 81)], 1
        ).flatten()[: n * d]
    else:
        planes = packet[pos:].view(bits, -1, 1)
        shifts = torch.arange(8, device=packet.device, dtype=torch.int32).to(
            torch.uint8
        )
        q = (planes[0] >> shifts) & 1
        for i in range(1, bits):
            q |= ((planes[i] >> shifts) & 1) << i
    z = q.view(n, d).float().mul_(2 / (max_code(bits))).sub_(1)
    stats = packet[HEADER:pos].view(torch.float16).float().view(-1, 2)
    if axis == "row":
        z.mul_(stats[:, 1:2]).add_(stats[:, :1])
    else:
        stats = stats.reshape(-1, d, 2)
        m = n // 256
        if m:
            z[: m * 256].view(m, 256, d).mul_(stats[:m, None, :, 1]).add_(
                stats[:m, None, :, 0]
            )
        if n % 256:
            z[m * 256 :].mul_(stats[-1, :, 1]).add_(stats[-1, :, 0])
    check(bool(torch.isfinite(z).all()), "non-finite reconstruction")
    return z.clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
