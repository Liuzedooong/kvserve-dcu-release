"""Qwen3.8 main-K/V and GDN compression for the AIME continuation experiment."""
from collections import defaultdict
import ctypes as C
from math import sqrt
from time import perf_counter

import torch

from codec_profiles import Profile
from codecs_ref import dequantize, fwht, group_rows, pack4, quantize, seed_for, signs, unpack4

# Shared LC qwen-opt67-tuned.hip fixed chain BIT_8 -> RZE_2 -> TUPL8_1.
LC_CHAIN = 4 | (42 << 8) | (66 << 16)


from search_profiles import AXES, Candidate, attention_settings


def group(entry):
    name = entry["name"]
    role = entry.get("role")
    if name.endswith(".self_attn.attn") and role in ("k", "v"):
        return "full_" + role
    if entry["kind"] == "linear" and name.endswith(".linear_attn"):
        return "gdn_" + ("ssm" if entry["data"].dtype == torch.float32 else "conv")
    return "exact"


def component_key(payload, entry, attention):
    rank = payload["rank"]
    # Qwen3.8 has two global main-KV heads. TP4 QKV projection replicates each
    # head on two contiguous ranks (shard_rank = tp_rank // replicas).
    head = rank if attention in ("uniform16", "mixed16_8") else rank // 2
    return f"{head}:{entry['name']}"


def attention_encode(entry, transform, levels, axis):
    value = entry["data"]
    if value.ndim != 3 or value.shape[1:] != (1, 256) or value.dtype != torch.bfloat16:
        raise ValueError("MixHQ search expects BF16 D256 with one local head")
    if axis not in AXES:
        raise ValueError(f"Unsupported axis {axis!r}")
    x = value.float()
    meta = {"n": x.numel(), "shape": list(x.shape), "dtype": "bfloat16"}
    if transform == "hadamard":
        seed = seed_for(entry)
        x = fwht(x * signs(x.shape, seed))
        meta["rht_seed"] = seed
    dim = {"channel": 0, "token": -1, "tensor": (0, 1, 2)}[axis]
    offset = x.amin(dim=dim, keepdim=True)
    scale = (x.amax(dim=dim, keepdim=True) - offset).clamp_min(1e-5) / (levels - 1)
    codes = ((x - offset) / scale).round().clamp(0, levels - 1).to(torch.uint8)
    return {"algorithm": "mixhq_affine", "data": pack4(codes) if levels <= 16 else codes.flatten(),
            "scale": scale, "offset": offset, "levels": levels, "meta": meta}


def restore_entry(encoded):
    if encoded.get("levels", 0) <= 16:
        return dequantize(encoded)
    meta = encoded["meta"]
    x = encoded["data"].reshape(meta["shape"]).float() * encoded["scale"] + encoded["offset"]
    if "rht_seed" in meta:
        x = fwht(x) * signs(x.shape, meta["rht_seed"])
    return x.to(torch.bfloat16)


def encode_entry(payload, entry, candidate, allocation):
    part = group(entry)
    value = entry["data"]
    if part.startswith("full"):
        fraction, kh, kl, vh, vl, axis_k, axis_v = attention_settings(candidate.attention)
        low = fraction and allocation[component_key(payload, entry, candidate.attention)]
        levels, axis = ((kl if low else kh, axis_k) if part == "full_k"
                        else (vl if low else vh, axis_v))
        return attention_encode(entry, candidate.transform, levels, axis)
    if part == "exact":
        return None
    if candidate.linear == "int4_affine_g64":
        return quantize(value, Profile("none", "raw", candidate.linear, "none"), entry, {})
    rows = group_rows(value.float(), 128)
    if candidate.linear == "int4_affine_g128":
        offset = rows.amin(-1, keepdim=True)
        scale = ((rows.amax(-1, keepdim=True) - offset) / 15).clamp_min(1e-30)
        codes = ((rows - offset) / scale).round().clamp(0, 15)
    else:
        # One FP32 scale, signed values -7..7 shifted into a nibble.
        scale = (rows.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-30)
        offset = -7 * scale
        codes = (rows / scale).round().clamp(-7, 7).to(torch.int8) + 7
    return {"algorithm": "int4", "data": pack4(codes), "scale": scale,
            "offset": offset, "meta": {"group": 128, "n": value.numel(),
            "shape": list(value.shape), "dtype": str(value.dtype).split(".")[-1]}}


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def encoded_bytes(encoded, symmetric=False):
    return sum(tensor_bytes(value) for key, value in encoded.items()
               if isinstance(value, torch.Tensor) and (not symmetric or key != "offset"))


def calibrate(paths, profiles):
    # Estimate the ranking for each distinct low-precision K/V representation once.
    prototypes = {}
    for transform, attention in profiles:
        fraction, _, kl, _, vl, axis_k, axis_v = attention_settings(attention)
        if fraction and fraction != 1000:
            legacy = attention == "mixed16_8"
            prototypes.setdefault((transform, kl, vl, axis_k, axis_v, legacy), {})
    identities = {True: set(), False: set()}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for entry in payload["entries"]:
            part = group(entry)
            if not part.startswith("full"):
                continue
            keys = {True: component_key(payload, entry, "mixed16_8"),
                    False: component_key(payload, entry, "explicit")}
            for legacy, key in keys.items():
                identities[legacy].add(key)
            x = entry["data"].float()
            energy = x.square().sum().item()
            for (transform, kl, vl, axis_k, axis_v, legacy), by_component in prototypes.items():
                levels, axis = (kl, axis_k) if part == "full_k" else (vl, axis_v)
                restore = restore_entry(attention_encode(entry, transform, levels, axis)).float()
                stat = by_component.setdefault(keys[legacy], [0., 0.])
                stat[0] += (x - restore).square().sum().item()
                stat[1] += energy
    plans = {}
    for transform, attention in profiles:
        fraction, _, kl, _, vl, axis_k, axis_v = attention_settings(attention)
        legacy = attention in ("uniform16", "mixed16_8")
        keys = identities[legacy]
        if 0 < fraction < 1000:
            scores = prototypes[transform, kl, vl, axis_k, axis_v, legacy]
            # Lower reconstruction error retains the low-precision allocation.
            ranked = sorted(keys, key=lambda key: (scores[key][0] / max(1e-30, scores[key][1]), key))
        else:
            ranked = sorted(keys)
        low = set(ranked[:round(len(ranked) * fraction / 1000)])
        plans[transform + "__" + attention] = {key: key in low for key in ranked}
    return plans


class LC:
    """Synchronous native HIP LC adapter. Only decodes frames from its own encoder."""

    def __init__(self, path):
        library = C.CDLL(str(path))
        pointer = C.c_void_p
        size = C.c_longlong
        types = [C.c_uint64, pointer, size, pointer, size, C.POINTER(size), pointer]
        self.maximum = library.lc_max_compressed_size
        self.maximum.argtypes, self.maximum.restype = [size], size
        self.encode = library.lc_encode_device_stream
        self.decode = library.lc_decode_device_stream
        for function in (self.encode, self.decode):
            function.argtypes, function.restype = types, C.c_int

    def roundtrip(self, symbols):
        n = symbols.numel()
        stream = torch.cuda.current_stream()
        begin = perf_counter()
        source = symbols.to("cuda")
        output = torch.empty(self.maximum(n), device=source.device, dtype=torch.uint8)
        length = C.c_longlong()
        rc = self.encode(LC_CHAIN, source.data_ptr(), n, output.data_ptr(), output.numel(),
                         C.byref(length), stream.cuda_stream)
        if rc or not 0 < length.value <= output.numel():
            raise RuntimeError(f"LC encode failed: {rc}, bytes={length.value}")
        host = output[:length.value].cpu()
        encoded_at = perf_counter()
        frame = host.to("cuda")
        restored = torch.empty_like(source)
        count = C.c_longlong()
        rc = self.decode(LC_CHAIN, frame.data_ptr(), host.numel(), restored.data_ptr(), n,
                         C.byref(count), stream.cuda_stream)
        recovered = restored.cpu()
        elapsed = perf_counter()
        if rc or count.value != n or not torch.equal(symbols, recovered):
            raise RuntimeError(f"LC roundtrip mismatch: {rc}, decoded={count.value}, expected={n}")
        return recovered, host.numel(), encoded_at - begin, elapsed - encoded_at


def roundtrip(payload, candidate, allocation, lc=None, scope="all"):
    parts = defaultdict(lambda: {"raw": 0, "packed": 0, "symbol_width_proxy_bytes": 0,
                                 "error": 0., "energy": 0.,
                                 "quantize_s": 0., "dequantize_s": 0., "lc_bytes": 0,
                                 "lc_encode_s": 0., "lc_decode_s": 0.})
    entries, main = [], defaultdict(set)
    for entry in payload["entries"]:
        part = group(entry)
        if scope != "all" and not part.startswith(scope):
            continue
        value = entry["data"]
        row = parts[part]
        row["raw"] += tensor_bytes(value)
        begin = perf_counter()
        encoded = encode_entry(payload, entry, candidate, allocation)
        row["quantize_s"] += perf_counter() - begin
        if part.startswith("full"):
            if value.ndim != 3 or value.shape[-1] != 256 or value.dtype != torch.bfloat16:
                raise ValueError("Unexpected main attention capture layout")
            main[entry["name"]].add(entry["role"])
        if encoded is None:
            row["packed"] += tensor_bytes(value)
            row["symbol_width_proxy_bytes"] += tensor_bytes(value)
            entries.append(entry)
            continue
        symmetric = part.startswith("gdn") and candidate.linear == "int4_symmetric_g128"
        metadata = encoded_bytes(encoded, symmetric) - tensor_bytes(encoded["data"])
        fixed_bytes = tensor_bytes(encoded["data"]) + metadata
        row["packed"] += fixed_bytes
        # Only a size proxy for screening. LC frame size is measured for finalists.
        if part.startswith("full"):
            width = (encoded["levels"] - 1).bit_length()
            row["symbol_width_proxy_bytes"] += (value.numel() * width + 7) // 8 + metadata
        else:
            row["symbol_width_proxy_bytes"] += fixed_bytes
        if lc is not None and part.startswith("full"):
            is_nibble = encoded["levels"] <= 16
            codes = (unpack4(encoded["data"], encoded["meta"]["n"]) if is_nibble
                     else encoded["data"])
            recovered, bytes_on_wire, enc, dec = lc.roundtrip(codes)
            encoded["data"] = pack4(recovered) if is_nibble else recovered
            row["lc_bytes"] += bytes_on_wire + metadata
            row["lc_encode_s"] += enc
            row["lc_decode_s"] += dec
        begin = perf_counter()
        decoded = restore_entry(encoded)
        row["dequantize_s"] += perf_counter() - begin
        if decoded.shape != value.shape or decoded.dtype != value.dtype or not torch.isfinite(decoded).all():
            raise ValueError(f"{candidate.name}: invalid reconstructed {part}")
        x, y = value.float(), decoded.float()
        row["error"] += (x - y).square().sum().item()
        row["energy"] += x.square().sum().item()
        entries.append({**entry, "data": decoded})
    if scope in ("all", "full") and (len(main) != 12 or any(roles != {"k", "v"} for roles in main.values())):
        raise ValueError(f"Expected twelve main-attention K/V pairs, got {main}")
    return {**payload, "entries": entries}, dict(parts)


def aggregate(parts, lc):
    total = defaultdict(lambda: defaultdict(float))
    for item in parts:
        for key, row in item.items():
            for stat, value in row.items():
                total[key][stat] += value
    for name, row in total.items():
        row["nrmse"] = sqrt(row["error"] / max(row["energy"], 1e-30))
        row["final_bytes"] = row["lc_bytes"] if lc and name.startswith("full") else row["packed"]
        for key in ("raw", "packed", "symbol_width_proxy_bytes", "lc_bytes", "final_bytes"):
            row[key] = int(row[key])
    return {key: dict(row) for key, row in total.items()}
