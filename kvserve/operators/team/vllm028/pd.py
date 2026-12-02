"""Binding for vLLM 0.28.1+das native Mooncake P/D."""
import asyncio
import hashlib

import torch

from kvserve_v1.compression.runtime.dcu import create_paged_runtime, resolve_profile


def select_transfer_profile(extra):
    """Select a startup-fixed codec without turning native Mooncake into a codec.

    The legacy kvserve_int4 boolean remains valid for older DCU deployments;
    explicit profiles cannot disagree with that legacy switch.
    """
    requested = extra.get("kvserve_profile")
    legacy = extra.get("kvserve_int4", False)
    if not isinstance(legacy, bool):
        raise TypeError("kvserve_int4 must be boolean")
    if legacy and requested not in (None, "int4-g128"):
        raise ValueError("Conflicting legacy INT4 and KVServe compression profile")
    if requested is None:
        return "int4-g128" if legacy else None
    if requested in ("raw", "disabled"):
        return None
    if not isinstance(requested, str):
        raise TypeError("kvserve_profile must be a string")
    return requested


class PagedTransfer:
    def __init__(self, worker, caches, capacity, profile="int4-g128"):
        if (worker.tp_size != 1 or worker.pp_size != 1
                or worker._physical_blocks_per_logical_kv_block != 1
                or len(worker.kv_cache_config.kv_cache_groups) != 1
                or type(worker.kv_cache_config.kv_cache_groups[0].kv_cache_spec).__name__
                != "FullAttentionSpec"
                or len(worker.block_len_per_layer) != len(caches)):
            raise ValueError("compressed P/D requires one dense FA group, TP1 and PP1")
        self.operator_profile = resolve_profile(profile)
        self.lock = asyncio.Lock()
        self.poisoned = False
        self.worker = worker
        tensors = [caches[key] for key in sorted(caches)]
        device = tensors[0].device
        torch.cuda.set_device(device)
        # Match only identical model, layer order, page shape and strides.
        model = worker.vllm_config.model_config
        layouts = [(key, tuple(caches[key].shape[1:]), caches[key].stride()[1:])
                   for key in sorted(caches)]
        identity = (self.operator_profile.format, model.model, model.revision, worker.block_size, layouts)
        self.profile = self.operator_profile.format + "-" + hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
        self.capacity = capacity
        self.batch = 8
        raw_bytes = sum(tensor[0].numel() * tensor.element_size()
                        for tensor in tensors)
        rows, stride = ((capacity, self.operator_profile.payload_bytes(raw_bytes))
                        if worker.is_kv_consumer else (self.batch, raw_bytes))
        wire = torch.zeros((rows, stride), dtype=torch.uint8, device=device)
        stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        self.runtime = create_paged_runtime(
            self.operator_profile, tensors, wire, stream, self.batch,
            encode=not worker.is_kv_consumer)
        self.ptr = wire.data_ptr()
        rc = worker.engine.batch_register_memory([self.ptr], [wire.numel()])
        if rc != 0:
            self.runtime.close()
            raise RuntimeError(f"unable to register KVServe Mooncake wire: {rc}")
        worker.seen_base_addresses.append(self.ptr)
        self.device = device

    def offsets(self, groups):
        offset = 0
        result = {}
        for key, block_groups in groups.items():
            if block_groups and len(block_groups) != 1:
                raise ValueError("compressed P/D expected one KV group")
            n = len(block_groups[0]) if block_groups else 0
            result[key] = offset
            offset += n
        if offset > self.capacity:
            raise ValueError(f"compressed P/D requires {offset} pages, capacity is {self.capacity}")
        return result

    def send(self, peer, dest, ids):
        for start in range(0, len(ids), self.batch):
            chunk = ids[start:start+self.batch]
            encoded = self.runtime.encode(chunk)
            encoded.event.synchronize()
            rc = self.worker._send_blocks(
                peer, [encoded.ptr+i*encoded.stride for i in range(len(chunk))],
                [dest+(start+i)*encoded.page_bytes for i in range(len(chunk))],
                [encoded.page_bytes]*len(chunk))
            if rc != 0:
                raise RuntimeError(f"Mooncake compressed transfer returned {rc}")
        return len(ids) * self.runtime.payload_bytes

    def restore(self, offset, ids):
        torch.cuda.set_device(self.device)
        self.runtime.decode([(offset+i, page) for i, page in enumerate(ids)]).synchronize()
