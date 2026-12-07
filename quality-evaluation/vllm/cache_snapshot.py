"""Logical cache capture and restore retained from the HYGON vLLM evaluation."""

from types import SimpleNamespace

import torch


def rank_id():
    from vllm.distributed import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank()


def live_requests(runner):
    if hasattr(runner, "requests"):
        return runner.requests
    state = runner.req_states
    requests = {}
    for rid, index in state.req_id_to_index.items():
        blocks = []
        for group, table in enumerate(runner.block_tables.block_tables):
            count = int(runner.block_tables.num_blocks.np[group, index])
            factor = runner.block_tables.blocks_per_kv_block[group]
            physical = table.gpu[index, :count].cpu().tolist()
            blocks.append([int(value) // factor for value in physical[::factor]])
        requests[rid] = SimpleNamespace(
            req_id=rid, num_prompt_tokens=int(state.prompt_len.np[index]),
            num_computed_tokens=int(state.num_computed_tokens_np[index]),
            block_ids=blocks, state_index=index,
        )
    return requests


def mamba_column(runner, req):
    if hasattr(runner, "mamba_state_idx"):
        return runner.mamba_state_idx[req.req_id]
    return int(runner.model_state._mamba_state_idx_gpu[req.state_index].item())


def layer_spec(group, name):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    spec = group.kv_cache_spec
    return spec.kv_cache_specs[name] if isinstance(spec, UniformTypeKVCacheSpecs) else spec


def main_cache(runner, name):
    view = runner.compilation_config.static_forward_context[name].kv_cache
    for tensor in runner.kv_caches:
        if (isinstance(tensor, torch.Tensor) and tensor.data_ptr() == view.data_ptr()
                and tensor.dtype == view.dtype and tensor.numel() == view.numel()):
            return tensor
    raise ValueError(f"No canonical cache view for {name}")


def collect_main(runner, name, group, spec, blocks, length):
    cache = main_cache(runner, name)
    factor = cache.shape[0] // runner.kv_cache_config.num_blocks
    width = spec.head_size
    if (cache.ndim != 4 or cache.dtype != torch.bfloat16 or factor < 1 or width != 256
            or spec.head_size_v != 256 or cache.shape[-1] != 512 or cache.shape[1] != 1):
        raise ValueError(f"Unexpected BF16 main KV layout for {name}: {cache.shape}")
    subblock_tokens = cache.shape[2]
    if factor * subblock_tokens != spec.block_size:
        raise ValueError(f"Main KV block geometry differs for {name}")
    rows = torch.arange(length, dtype=torch.long)
    logical = rows // spec.block_size
    subblock = (rows % spec.block_size) // subblock_tokens
    slot = rows % subblock_tokens
    physical = torch.as_tensor(blocks, dtype=torch.long)[logical]
    if torch.any(physical <= 0):
        raise ValueError(f"Missing allocated prefill blocks for {name}")
    values = cache[(physical * factor + subblock).to(cache.device), :, slot.to(cache.device), :].cpu()
    address = {"logical_pages": logical, "subblocks": subblock, "slots": slot, "factor": factor}
    return [
        {"name": name, "group": group, "kind": "attention", "role": role,
         "channel": (start, stop), "address": address, "data": values[..., start:stop].contiguous()}
        for role, start, stop in (("k", 0, width), ("v", width, 2 * width))
    ]


def capture(runner, req, length):
    from vllm.v1.kv_cache_interface import MambaSpec

    context = runner.compilation_config.static_forward_context
    entries = []
    main, gdn = set(), set()
    for group, block_group in enumerate(runner.kv_cache_config.kv_cache_groups):
        for name in block_group.layer_names:
            if name.endswith(".self_attn.attn"):
                main.add(name)
                entries.extend(collect_main(runner, name, group, layer_spec(block_group, name),
                                            req.block_ids[group], length))
            elif name.endswith(".linear_attn") and isinstance(layer_spec(block_group, name), MambaSpec):
                gdn.add(name)
                block = req.block_ids[group][mamba_column(runner, req)]
                if block <= 0:
                    raise ValueError(f"Missing allocated GDN state for {name}")
                buffers = context[name].kv_cache
                if len(buffers) != 2 or {buf.dtype for buf in buffers} != {torch.float32, torch.bfloat16}:
                    raise ValueError(f"Unexpected GDN recurrent/conv state for {name}")
                for index, vector in enumerate(buffers):
                    entries.append({"name": name, "group": group, "kind": "linear", "state_index": index,
                                    "data": vector[block:block + 1].cpu().contiguous()})
    if len(main) != 12 or len(gdn) != 36:
        raise ValueError(f"Incomplete cache snapshot: {len(main)} attention, {len(gdn)} GDN layers")
    return {"entries": entries, "rank": rank_id(), "prompt_tokens": length,
            "main_layers": len(main), "gdn_layers": len(gdn)}


def restore(runner, req, entries):
    context = runner.compilation_config.static_forward_context
    for entry in entries:
        name, group, data = entry["name"], entry["group"], entry["data"]
        blocks = req.block_ids[group]
        if entry["kind"] == "linear":
            block = blocks[mamba_column(runner, req)]
            cache = context[name].kv_cache[entry["state_index"]]
            if block <= 0 or cache[block:block + 1].shape != data.shape or cache.dtype != data.dtype:
                raise ValueError(f"Invalid GDN writeback for {name}")
            cache[block:block + 1].copy_(data.to(cache.device))
        else:
            cache = main_cache(runner, name)
            address = entry["address"]
            physical = torch.as_tensor(blocks, dtype=torch.long)[address["logical_pages"]]
            if torch.any(physical <= 0) or data.dtype != cache.dtype:
                raise ValueError(f"Invalid prefill writeback for {name}")
            block = (physical * address["factor"] + address["subblocks"]).to(cache.device)
            slot = address["slots"].to(cache.device)
            start, stop = entry["channel"]
            cache[block, :, slot, start:stop] = data.to(cache.device)
    torch.cuda.synchronize()


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
