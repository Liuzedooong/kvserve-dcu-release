"""Evaluate on the release engine by replacing a request's full prefill state once."""

import json
from pathlib import Path

import torch

from quality_codec import FixedCodec
from quality_inputs import token_fingerprint


OUTPUT = Path("/work")
PACKAGE = Path("/evaluation")
COMPRESSED_RID = "quality-compressed-"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def main_kv_rows(buffer, slots, role, page_size):
    if buffer.dtype != torch.bfloat16:
        raise ValueError("The fixed presets require a BF16 main KV cache")
    if buffer.ndim == 3 and buffer.shape[1:] == (1, 256):
        indices = (slots,)
    elif buffer.ndim == 4 and role == "k" and buffer.shape[1:] == (1, page_size, 256):
        indices = (slots // page_size, slice(None), slots % page_size, slice(None))
    elif buffer.ndim == 4 and role == "v" and buffer.shape[1:] == (1, 256, page_size):
        indices = (slots // page_size, slice(None), slice(None), slots % page_size)
    else:
        raise ValueError(f"Unknown release main-KV layout for {role}: {tuple(buffer.shape)}")
    return buffer, indices


def collect_targets(scheduler, request, length):
    req_pool = scheduler.req_to_token_pool
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    if type(pool).__name__ != "QSATokenToKVPool" or pool.page_size != 64:
        raise ValueError("Expected the release's paged Qwen QSA pool")
    if getattr(pool.full_kv_pool, "use_hnd", False):
        raise ValueError("Quality evaluation expects the release HCU FA cache layout")
    layers = sorted(pool.full_attention_layer_id_mapping)
    if len(layers) != 12:
        raise ValueError("Expected all 12 main attention layers")
    if request.req_pool_idx is None or request.mamba_pool_idx is None:
        raise ValueError("First decode has no live request and GDN cache slots")
    slots = req_pool.req_to_token[request.req_pool_idx, :length].long()
    if slots.numel() != length or torch.any(slots < pool.page_size).item() or slots.unique().numel() != length:
        raise ValueError("Invalid prefill token locations")

    entries, targets = [], []
    for layer in layers:
        for role, buffer in zip(("k", "v"), pool.get_kv_buffer(layer)):
            tensor, indices = main_kv_rows(buffer, slots, role, pool.page_size)
            values = tensor[indices].to("cpu").contiguous()
            if values.shape != (length, 1, 256):
                raise ValueError(f"Incomplete main KV for layer {layer}/{role}")
            entries.append({"name": f"model.layers.{layer}.self_attn.attn", "kind": "attention",
                            "role": role, "data": values})
            targets.append((tensor, indices))

    # Only the live GDN recurrent and convolution states are touched. QSA,
    # PLE and other auxiliary slot state remain in their native buffers.
    slot = int(req_pool.translate_mamba_indices(request.mamba_pool_idx).item())
    state = req_pool.mamba_pool.mamba_cache
    linear_layers = req_pool.mamba_pool.mamba_layer_ids
    if (req_pool.mamba_pool is not pool.mamba_pool or len(linear_layers) != 36 or not 0 < slot < state.temporal.shape[1]
            or state.temporal.dtype != torch.float32 or len(state.conv) != 1 or state.conv[0].dtype != torch.bfloat16):
        raise ValueError("Expected live FP32 recurrent and BF16 convolution state for 36 GDN layers")
    for index, layer in enumerate(linear_layers):
        for tensor in (state.temporal, *state.conv):
            indices = (index, slot)
            entries.append({"name": f"model.layers.{layer}.linear_attn", "kind": "linear",
                            "data": tensor[indices].to("cpu").contiguous()})
            targets.append((tensor, indices))
    return entries, targets


def run_quality_scheduler(*args, **kwargs):
    from sglang.srt.managers import scheduler as runtime

    original = runtime.Scheduler.run_batch
    codec = None
    routes = None

    @torch.inference_mode()
    def run_batch(scheduler, batch, *batch_args, **batch_kwargs):
        nonlocal codec, routes
        if batch.forward_mode.is_decode():
            for index, req in enumerate(batch.reqs):
                if not req.rid.startswith(COMPRESSED_RID):
                    continue
                if req.retraction_count:
                    raise ValueError(f"The compressed request was retracted: {req.rid}")
                if getattr(req, "_quality_restored", False):
                    continue
                if codec is None:
                    torch.set_num_threads(2)
                    plan = json.loads((OUTPUT / "plan.json").read_text())
                    routes = json.loads((OUTPUT / "routing.json").read_text())
                    codec = FixedCodec(plan["config"]["preset"], PACKAGE / "src" / "lc.so", OUTPUT / "scratch")
                sid = req.rid.removeprefix(COMPRESSED_RID)
                route = routes[sid]
                length = route["length"]
                if (scheduler.enable_overlap or req.decode_batch_idx != 1 or len(req.output_ids) != 1
                        or length != len(req.origin_input_ids) or int(batch.seq_lens_cpu[index]) != length + 1):
                    raise ValueError(f"Invalid first decode boundary for {sid}")
                if token_fingerprint(req.origin_input_ids) != route["token_sha256"]:
                    raise ValueError(f"SGLang prompt differs from the frozen token IDs for {sid}")
                rank = scheduler.ps.tp_rank
                entries, targets = collect_targets(scheduler, req, length)
                decoded, info = codec.restore(entries, route, rank, length)
                for (buffer, indices), value in zip(targets, decoded):
                    buffer[indices] = value.to(buffer.device)
                torch.cuda.current_stream().synchronize()
                req._quality_restored = True
                receipt = OUTPUT / "receipts" / sid / f"rank{rank}.json"
                write_json(receipt, {"sample_id": sid, "rank": rank, "prompt_tokens": length,
                                     "main_layers": 12, "gdn_layers": 36, "before_first_decode": True, **info})
        return original(scheduler, batch, *batch_args, **batch_kwargs)

    runtime.Scheduler.run_batch = run_batch
    return runtime.run_scheduler_process(*args, **kwargs)
