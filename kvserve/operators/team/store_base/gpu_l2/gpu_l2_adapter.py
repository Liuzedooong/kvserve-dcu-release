"""Experimental same-device INT4 L2 through a vLLM Store adapter.

The Mooncake client only supplies connector setup and buffer registration.
Lookup, PUT and GET use this process's HBM, never Mooncake GET or host KV.
Supported workload: TP=1, one full-attention group, serial HTTP requests.
"""
from __future__ import annotations

from collections import OrderedDict
import functools
import importlib
import json
import logging
import math
import os
import threading
import time
import types

import numpy as np
import torch
from leases import RequestLeases

from gather_scatter import copy_segments

LOG = logging.getLogger(__name__)
NOT_FOUND = -704
NO_CAPACITY = -200


def event(path, kind, **fields):
    record = dict(event=kind, monotonic_ns=time.monotonic_ns(),
                  wall_ns=time.time_ns(), pid=os.getpid(), **fields)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    if path:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    LOG.warning("GPU_L2 %s", line.rstrip())


class GPUResidentStore:
    def __init__(self, underlying, config):
        self._underlying = underlying
        if config.get("format", "int4") != "int4":
            raise ValueError("this arm requires format=int4")
        self.lease_mode = config.get("lease_mode", "serial")
        self.concurrent_no_evict = config.get("concurrent_no_evict", False)
        if not isinstance(self.concurrent_no_evict, bool):
            raise ValueError("concurrent_no_evict must be a boolean")
        if self.lease_mode not in ("serial", "request"):
            raise ValueError("lease_mode must be serial or request")
        if self.lease_mode == "serial" and config.get("serial_requests") is not True:
            raise ValueError("serial lease mode requires serial_requests=true")
        if self.lease_mode == "request" and config.get("serial_requests") is True:
            raise ValueError("request leases require serial_requests=false")
        self.total_budget = int(config["total_kv_budget_bytes"])
        self.metadata_reserve = int(config.get("metadata_reserve_bytes", 64 << 20))
        self.max_l2 = int(config.get("l2_budget_bytes", self.total_budget))
        self.batch_size = int(config.get("descriptor_batch_size", 32))
        if min(self.total_budget, self.max_l2, self.batch_size) <= 0 or self.metadata_reserve < 0:
            raise ValueError("invalid GPU L2 budget")
        self.encode_backend = config.get("encode_backend", "original")
        self.matched_workspace = config.get("matched_fused_workspace", False)
        if (self.encode_backend not in ("original", "fused")
                or not isinstance(self.matched_workspace, bool)
                or self.encode_backend == "fused" and not self.matched_workspace):
            raise ValueError("fused encoding requires the matched workspace")
        if self.matched_workspace and not 1 <= self.batch_size <= 16:
            raise ValueError("matched workspace requires a batch size between 1 and 16")
        self.restore_backend = config.get("restore_backend", "original")
        if (self.restore_backend not in ("original", "paged")
                or self.restore_backend == "paged" and not self.matched_workspace):
            raise ValueError("paged restore requires the matched workspace")
        self.paged_restore = None
        self.codec = importlib.import_module(config.get("codec_module", "int4_codec"))
        self.event_log = config.get("event_log")
        self.lock = threading.RLock()
        self.local = threading.local()
        self.entries = OrderedDict()
        self.pinned = set()
        self.request_leases = RequestLeases()
        self.free = []
        self.regions = []
        self.registered = {}
        self.pool = self.scratch = self.desc_gpu = self.desc_host = self.stream = None
        self.staging = self.slot_ids_host = self.slot_ids_gpu = self.matched_page_bases = None
        self.fused_encoder = self.native_module = self.native_plan = None
        self.encode_start_event = self.encode_end_event = self.commit_end_event = None
        self.worker = self.device = None
        self.closed = False
        self.failed = False
        self.lease = 0
        self.next_load_id = 0
        self.stats = {key: 0 for key in (
            "lookup_calls", "lookup_keys", "lookup_hits", "lookup_misses",
            "put_calls", "put_keys", "put_inserted", "put_existing", "put_rejected",
            "evicted", "get_calls", "get_keys", "get_hits", "get_misses",
            "get_restored_bytes", "get_payload_bytes")}

    def __getattr__(self, name):
        return getattr(self._underlying, name)

    def _event(self, kind, **fields):
        event(self.event_log, kind, request_id=getattr(self.local, "request_id", None),
              load_id=getattr(self.local, "load_id", None),
              **fields)

    def register_buffer(self, address, length):
        # The native worker registers every KV storage before bind(). This L2
        # does not hand these addresses to Mooncake's transfer engine.
        address, length = int(address), int(length)
        if address <= 0 or length <= 0:
            raise ValueError("invalid GPU storage registration")
        with self.lock:
            previous = self.registered.get(address)
            if previous is not None and previous != length:
                raise ValueError("conflicting GPU storage registration")
            self.registered[address] = length
            return 0

    def unregister_buffer(self, address):
        with self.lock:
            # If the worker releases a region while this prototype is live,
            # disable all future hits before relinquishing the registration.
            if int(address) not in self.registered:
                return NOT_FOUND
            if self.pool is not None:
                self.failed = True
                if self.stream is not None:
                    self.stream.synchronize()
                self.entries.clear()
                self.pinned.clear()
                self.request_leases.clear()
            del self.registered[int(address)]
            return 0

    def bind(self, worker, kv_caches):
        if self.lease_mode == "request" and self.worker is not None:
            raise ValueError("GPU L2 is already bound")
        if worker.tp_size != 1 or len(worker.token_dbs) != 1:
            raise ValueError("GPU L2 requires TP=1 and one full-attention group")
        group = worker._kv_cache_groups[0]
        if type(group.kv_cache_spec).__name__ != "FullAttentionSpec":
            raise ValueError("GPU L2 only supports FullAttentionSpec")
        if worker.num_blocks < 3:
            raise ValueError("GPU L2 needs at least three cache blocks")
        layout = worker.cache_config.get_resolved_kv_cache_layout()
        if not layout.is_layer_compact or not layout.is_block_compact:
            raise ValueError(f"unsupported non-compact KV layout {layout}")
        db = worker.token_dbs[0]
        if (type(db.store_layout).__name__ != "RankLocalStoreLayout"
                or db.block_size != db.hash_block_size
                or len(db.store_layout.local_shard_ids) != 1
                or len(worker._lookup_key_prefixes[0]) != 1
                or worker.disk_offload_buffer_budget_bytes is not None):
            raise ValueError("GPU L2 requires one rank-local shard and one hash per block")
        tensors = list(kv_caches.values())
        if not tensors or any(not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16
                              or t.device.type != "cuda" for t in tensors):
            raise ValueError("GPU L2 requires BF16 device KV-cache tensors")
        if len({t.device for t in tensors}) != 1:
            raise ValueError("GPU L2 requires exactly one device")
        self.device = tensors[0].device
        self.worker = worker
        torch.cuda.set_device(self.device)
        storages = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            base, length = int(storage.data_ptr()), int(storage.nbytes())
            if base in storages and storages[base] != length:
                raise ValueError("inconsistent registered storage")
            storages[base] = length
        self.regions = sorted((base, base + length) for base, length in storages.items())
        if self.registered != storages:
            raise ValueError("worker-registered buffers differ from KV storages")
        active = sum(storages.values())
        # Establish each layer's complete logical block from the actual tensor
        # geometry. A block-outermost layer stride can span unrelated pages and
        # is intentionally rejected, even when it remains inside the storage.
        pages = {}
        tensor_by_base = {}
        for tensor in tensors:
            if tensor.shape[0] != worker.num_blocks:
                raise ValueError("kernel/manager block splitting is unsupported")
            expected = 1
            for stride, extent in sorted((int(s), int(n)) for s, n in
                                         zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1):
                if stride != expected:
                    raise ValueError("KV logical block has padding, gaps, or overlaps")
                expected *= extent
            page_bytes = expected * tensor.element_size()
            if int(tensor.stride(0)) * tensor.element_size() != page_bytes:
                raise ValueError("KV block stride is not its exact contiguous page")
            if tensor.ndim != 5 or tensor.shape[1] != 2 or int(tensor.stride(1)) * tensor.element_size() != page_bytes // 2:
                raise ValueError("expected a compact K/V split within each page")
            base = int(tensor.data_ptr())
            if base in pages and pages[base] != page_bytes:
                raise ValueError("inconsistent duplicate layer page")
            pages[base] = page_bytes
            tensor_by_base[base] = tensor
        layer_ranges = sorted((base, base + worker.num_blocks * size) for base, size in pages.items())
        if any(end > next_start for (_, end), (next_start, _) in zip(layer_ranges, layer_ranges[1:])):
            raise ValueError("distinct KV layer regions overlap")
        if any(not any(start <= a and b <= end for start, end in self.regions)
               for a, b in layer_ranges):
            raise ValueError("layer region exceeds registered storage")
        addresses, sizes = db.prepare_value_for_block(0)
        self.raw_bytes = sum(int(n) for n in sizes)
        self.num_segments = len(sizes)
        if (not self.num_segments or self.raw_bytes <= 0 or self.raw_bytes % 256
                or len(addresses) != self.num_segments):
            raise ValueError("unexpected registered Store layout")
        self.block_tokens = db.block_size
        self.num_blocks = worker.num_blocks
        self.page_templates = [(int(a), int(n)) for a, n in zip(addresses, sizes)]
        self.tensor_pages = [tensor_by_base[base] for base, _ in self.page_templates]
        if len(set(self.page_templates)) != len(self.page_templates) or set(self.page_templates) != set(pages.items()):
            raise ValueError("Store descriptors differ from exact layer pages")
        for block_id in (0, 1, worker.num_blocks - 1):
            block_addrs, block_sizes = db.prepare_value_for_block(block_id)
            if self._validate_vectors(block_addrs, block_sizes) != block_id:
                raise ValueError("Store block descriptor validation failed")
        # Exactly N/2 u8 codes and N/128 FP32 scales for N BF16 values.
        n = self.raw_bytes // 2
        self.code_bytes = n // 2
        self.slot_bytes = self.code_bytes + (n // 128) * 4
        self.descriptor_bytes = self.batch_size * 3 * self.num_segments * 8
        self.staging_bytes = self.batch_size * self.slot_bytes if self.matched_workspace else 0
        self.matched_base_bytes = self.num_segments * 8 if self.matched_workspace else 0
        self.slot_id_bytes = self.batch_size * 4 if self.matched_workspace else 0
        remaining = (self.total_budget - active - self.raw_bytes
                     - self.descriptor_bytes - self.metadata_reserve
                     - self.staging_bytes - self.matched_base_bytes - self.slot_id_bytes)
        slots = min(self.max_l2, remaining) // self.slot_bytes
        if slots < 1:
            raise ValueError(f"budget cannot hold a block: total={self.total_budget}, "
                             f"active={active}, scratch={self.raw_bytes}, "
                             f"descriptors={self.descriptor_bytes}, metadata_reserve={self.metadata_reserve}")
        pool_bytes = slots * self.slot_bytes
        before_allocated = torch.cuda.memory_allocated(self.device)
        before_reserved = torch.cuda.memory_reserved(self.device)
        self.pool = torch.empty((slots, self.slot_bytes), dtype=torch.uint8, device=self.device)
        self.scratch = torch.empty(self.raw_bytes, dtype=torch.uint8, device=self.device)
        self.desc_gpu = torch.empty((self.batch_size, 3, self.num_segments),
                                    dtype=torch.int64, device=self.device)
        self.desc_host = torch.empty((self.batch_size, 3, self.num_segments),
                                     dtype=torch.int64, pin_memory=True)
        self.desc_host_np = self.desc_host.numpy()
        self.stream = torch.cuda.Stream(device=self.device)
        if self.matched_workspace:
            self.staging = torch.empty((self.batch_size, self.slot_bytes),
                                       dtype=torch.uint8, device=self.device)
            self.slot_ids_gpu = torch.empty(self.batch_size, dtype=torch.int32, device=self.device)
            self.slot_ids_host = torch.empty(self.batch_size, dtype=torch.int32, pin_memory=True)
            self.encode_start_event = torch.cuda.Event(enable_timing=True)
            self.encode_end_event = torch.cuda.Event(enable_timing=True)
            self.commit_end_event = torch.cuda.Event(enable_timing=True)
            if self.encode_backend == "fused":
                if (not torch.cuda.get_device_properties(self.device).gcnArchName.startswith("gfx936")
                        or self.num_segments != 36 or self.raw_bytes != 36 * 256 * 1024
                        or any(size != 256 * 1024 or base % 4
                               for base, size in self.page_templates)
                        or self.num_blocks > 32768):
                    raise ValueError("unsupported fused GPU L2 page geometry")
                from mooncake_fused_encode import FusedInt4Encoder
                self.fused_encoder = FusedInt4Encoder(
                    self.page_templates, self.num_blocks, self.staging, self.stream,
                    max_batch=self.batch_size, tensor_pages=self.tensor_pages,
                    wire_stride_bytes=self.slot_bytes)
                self.fused_encoder.warmup()
                self.native_module = importlib.import_module("scnet_native_submit")
                lengths = tuple(size for _, size in self.page_templates)
                vectors = tuple(tuple(base + block * size for base, size in self.page_templates)
                                for block in range(self.num_blocks))
                plan = self.fused_encoder.plans[1]
                self.native_plan = self.native_module.make_plan(
                    vectors, lengths, self.fused_encoder, self.page_templates[0][0],
                    self.fused_encoder.page_bytes, self.num_blocks, self.batch_size,
                    self.fused_encoder.kernel.function, self.stream.cuda_stream,
                    self.fused_encoder.page_bases.data_ptr(), self.staging.data_ptr(),
                    plan.grid_x, self.num_segments, plan.block_threads, plan.shared)
            else:
                # Reserve the same GPU bytes and address-table lifetime as the
                # fused arm, so both arms receive the same L2 slot capacity.
                with torch.cuda.stream(self.stream):
                    self.matched_page_bases = torch.tensor(
                        [base for base, _ in self.page_templates], dtype=torch.int64,
                        device=self.device)
        if self.restore_backend == "paged":
            from paged_int4_restore import PagedInt4Restore
            if not torch.cuda.get_device_properties(self.device).gcnArchName.startswith("gfx936"):
                raise ValueError("paged GPU L2 restore is validated on gfx936")
            bases = (self.fused_encoder.page_bases if self.fused_encoder is not None
                     else self.matched_page_bases)
            with torch.cuda.stream(self.stream):
                self.paged_restore = PagedInt4Restore(
                    self.page_templates, self.num_blocks, bases, self.desc_host, self.desc_gpu,
                    vectors=vectors if self.fused_encoder is not None else None)
                self.paged_restore.warmup(self.pool, self.slot_bytes)
        # Materialize/touch the whole arena rather than relying only on an
        # allocation declaration. The owner still verifies physical HBM with
        # the device monitor and allocator evidence during the smoke test.
        with torch.cuda.stream(self.stream):
            self.pool.zero_()
            self.scratch.zero_()
            self.desc_gpu.zero_()
            if self.matched_workspace:
                self.staging.zero_()
                self.slot_ids_gpu.zero_()
        self.stream.synchronize()
        self.free = list(reversed(range(slots)))
        # Cache allocation/initialization is on the model's default stream.
        # Wait before the out-of-band self-check reads and restores its pages.
        torch.cuda.synchronize(self.device)
        self._self_check_codec()
        self._self_check_scatter()
        self._install_lookup_hook()
        self._install_scheduler_decision_hook()
        self._install_request_hooks()
        charged = (active + self.raw_bytes + self.descriptor_bytes + pool_bytes + self.metadata_reserve
                   + self.staging_bytes + self.matched_base_bytes + self.slot_id_bytes)
        self._event("bound", active_bf16_storage_bytes=active, workspace_bytes=self.raw_bytes,
                    descriptor_bytes=self.descriptor_bytes, pool_bytes=pool_bytes,
                    staging_bytes=self.staging_bytes, matched_page_base_bytes=self.matched_base_bytes,
                    slot_id_bytes=self.slot_id_bytes, matched_fused_workspace=self.matched_workspace,
                    encode_backend=self.encode_backend,
                    metadata_reserve_bytes=self.metadata_reserve, charged_bytes=charged,
                    budget_bytes=self.total_budget, budget_spare_bytes=self.total_budget-charged,
                    raw_object_bytes=self.raw_bytes, codes_per_slot=self.code_bytes,
                    scales_per_slot=self.slot_bytes-self.code_bytes, slots=slots,
                    block_tokens=self.block_tokens, segments=self.num_segments,
                    allocated_delta=torch.cuda.memory_allocated(self.device)-before_allocated,
                    reserved_delta=torch.cuda.memory_reserved(self.device)-before_reserved,
                    device=str(self.device), cache_layout=layout.name,
                    serial_requests_required=self.lease_mode == "serial",
                    lease_mode=self.lease_mode, concurrent_no_evict=self.concurrent_no_evict)

    def _transfer_check_block(self, block_id, *, scatter):
        addresses = [base + block_id * size for base, size in self.page_templates]
        lengths = [size for _, size in self.page_templates]
        self._descriptors(self.desc_host_np[0], addresses, lengths)
        with torch.cuda.stream(self.stream):
            self.desc_gpu[0].copy_(self.desc_host[0], non_blocking=True)
            copy_segments(self.desc_gpu[0], self.scratch, self.num_segments,
                          max(lengths), scatter=scatter)
        self.stream.synchronize()

    def _read_check_block(self, block_id):
        self._transfer_check_block(block_id, scatter=False)
        return self.scratch.cpu()

    def _self_check_codec(self):
        # Exactly representable BF16 inputs, including +/-7 and half ties.
        # CPU arithmetic supplies an independent INT4 code and BF16 reference.
        values = [((i * 37) % 113 - 56) / 8 for i in range(128)]
        reference_q = [max(-7, min(7, int(math.copysign(math.floor(abs(x) + .5), x))))
                       for x in values]
        reference_codes = [reference_q[i] + 8 + ((reference_q[i + 1] + 8) << 4)
                           for i in range(0, 128, 2)]
        source = torch.tensor(values, dtype=torch.bfloat16)
        expected = torch.tensor(reference_q, dtype=torch.bfloat16)
        codes, scales = self._views(0)
        with torch.cuda.stream(self.stream):
            self.scratch[:256].copy_(source.view(torch.uint8), non_blocking=False)
            self.codec.quantize_into(self.scratch[:256].view(torch.bfloat16), codes[:64], scales[:1])
            self.codec.dequantize_into(codes[:64], scales[:1], self.scratch[:256].view(torch.bfloat16))
        self.stream.synchronize()
        codes_ok = codes[:64].cpu().tolist() == reference_codes
        scale_ok = scales[:1].cpu().item() == 1.0
        decode_ok = bool(torch.equal(self.scratch[:256].view(torch.bfloat16).cpu(), expected))
        self._event("codec_self_check", codes_ok=codes_ok, scale_ok=scale_ok,
                    decode_ok=decode_ok, elements=128, before_worker_threads=True)
        if not (codes_ok and scale_ok and decode_ok):
            raise RuntimeError("GPU INT4 codec self-check failed; refusing service")

    def _self_check_scatter(self):
        # This runs once before transfer threads or user requests. Only CPU
        # copies are additional; the GPU path reuses the charged scratch and
        # one as-yet unused pool slot. Restore the target before returning.
        def same_bytes(left, right):
            # Uninitialized cache can contain NaNs; compare the restored BF16
            # bytes, including NaN payloads, instead of numeric equality.
            return torch.equal(left.contiguous().view(torch.uint8),
                               right.contiguous().view(torch.uint8))

        neighbors = (0, 2)
        target_raw_before = self._read_check_block(1)
        # Read through each original layer tensor, not through our gather path.
        before = {(layer, block): tensor[block].cpu()
                  for layer, tensor in enumerate(self.tensor_pages) for block in (0, 1, 2)}
        target_ok = neighbors_ok = restored_ok = tensor_ok = False
        neighbor_restored = True
        modified_neighbor = False
        try:
            with torch.cuda.stream(self.stream):
                offset = 0
                for layer, (_, size) in enumerate(self.page_templates):
                    half = size // 2
                    self.scratch[offset:offset+half].view(torch.bfloat16).fill_(1 + layer / 128)
                    self.scratch[offset+half:offset+size].view(torch.bfloat16).fill_(2 + layer / 64)
                    offset += size
                codes, scales = self._views(0)
                self.codec.quantize_into(self.scratch.view(torch.bfloat16), codes, scales)
                self.codec.dequantize_into(codes, scales, self.scratch.view(torch.bfloat16))
            self.stream.synchronize()
            expected = self.scratch.cpu()
            self._transfer_check_block(1, scatter=True)
            observed = self._read_check_block(1)
            target_ok = bool(torch.equal(expected, observed))
            tensor_ok = all(bool(torch.all(tensor[1, 0].cpu() == (1 + layer / 128))) and
                            bool(torch.all(tensor[1, 1].cpu() == (2 + layer / 64)))
                            for layer, tensor in enumerate(self.tensor_pages))
            neighbors_ok = all(same_bytes(before[(layer, block)], tensor[block].cpu())
                               for layer, tensor in enumerate(self.tensor_pages)
                               for block in neighbors)
            if self.fused_encoder is not None:
                # Also check a distinct logical block whose original bytes
                # were preserved above. This exercises two batch lanes with
                # real, independently validated per-layer tensor addresses.
                modified_neighbor = True
                with torch.cuda.stream(self.stream):
                    for tensor in self.tensor_pages:
                        tensor[0].zero_()
                self.stream.synchronize()
                blocks = [1, 0] if self.batch_size >= 2 else [1]
                references = []
                for block in blocks:
                    self._transfer_check_block(block, scatter=False)
                    with torch.cuda.stream(self.stream):
                        codes, scales = self._views(0)
                        self.codec.quantize_into(self.scratch.view(torch.bfloat16), codes, scales)
                    self.stream.synchronize()
                    references.append(self.pool[0].cpu())
                addresses = [[base + block * size for base, size in self.page_templates]
                             for block in blocks]
                lengths = [[size for _, size in self.page_templates] for _ in blocks]
                submitted = self.native_module.encode(self.native_plan, addresses, lengths, 0, len(blocks))
                if submitted is not None:
                    raise RuntimeError("fused self-check did not use native submission")
                self.stream.synchronize()
                fused_ok = all(torch.equal(self.staging[index].cpu(), expected)
                               for index, expected in enumerate(references))
                self._event("fused_self_check", native_submit=True,
                            original_gpu_payload_equal=fused_ok,
                            source_blocks=blocks, payload_bytes=self.slot_bytes,
                            before_worker_threads=True)
                if not fused_ok:
                    raise RuntimeError("fused INT4 payload differs from original GPU codec")
        finally:
            with torch.cuda.stream(self.stream):
                if modified_neighbor:
                    for layer, tensor in enumerate(self.tensor_pages):
                        tensor[0].copy_(before[(layer, 0)], non_blocking=False)
                self.scratch.copy_(target_raw_before, non_blocking=False)
            self._transfer_check_block(1, scatter=True)
            restored_ok = all(same_bytes(before[(layer, 1)], tensor[1].cpu())
                              for layer, tensor in enumerate(self.tensor_pages))
            if modified_neighbor:
                neighbor_restored = all(same_bytes(before[(layer, 0)], tensor[0].cpu())
                                        for layer, tensor in enumerate(self.tensor_pages))
            self._event("scatter_self_check", target_readback_ok=target_ok,
                        tensor_kv_sentinels_ok=tensor_ok, neighbors_unchanged=neighbors_ok,
                        target_restored=restored_ok, neighbor_restored=neighbor_restored,
                        distinct_sentinels=2*len(self.tensor_pages),
                        target_block=1, neighbor_blocks=list(neighbors),
                        extra_gpu_buffer_bytes=0, before_worker_threads=True)
        if not (target_ok and tensor_ok and neighbors_ok and restored_ok and neighbor_restored):
            raise RuntimeError("GPU KV scatter self-check failed; refusing service")

    def _install_lookup_hook(self):
        original = self.worker.lookup
        store = self

        @functools.wraps(original)
        def lookup(instance, num_tokens, block_hashes, request_id=None):
            with store.lock:
                old_pins = (len(store.pinned) if store.lease_mode == "serial"
                            else len(store.request_leases.references))
                if store.lease_mode == "serial":
                    store.pinned.clear()
                store.lease += 1
                store.local.in_lookup = True
                store.local.lookup_candidates = None
                store.local.lookup_results = None
                try:
                    result = original(num_tokens, block_hashes)
                    candidates = store.local.lookup_candidates or []
                    results = store.local.lookup_results or []
                    hit_length = int(result.hit_length)
                    if hit_length < 0 or hit_length % store.block_tokens:
                        raise ValueError("lookup returned a non-block-aligned prefix")
                    count = hit_length // store.block_tokens
                    if count > len(candidates) or any(value != 1 for value in results[:count]):
                        raise ValueError("lookup prefix disagrees with queried keys")
                    request_id = request_id or getattr(store.local, "lease_request_id", None)
                    if store.lease_mode == "request":
                        if request_id is None:
                            raise RuntimeError("GPU L2 lookup requires a scheduler request ID")
                        store.request_leases.replace(request_id, candidates[:count])
                    for key in candidates[:count]:
                        if store.lease_mode == "serial":
                            store.pinned.add(key)
                        store.entries.move_to_end(key)
                    store.stats["lookup_calls"] += 1
                    store.stats["lookup_keys"] += len(candidates)
                    store.stats["lookup_hits"] += sum(results)
                    store.stats["lookup_misses"] += len(candidates) - sum(results)
                    store._event("lookup", keys=len(candidates), hits=sum(results),
                                 prefix_tokens=hit_length,
                                 pinned=(len(store.pinned) if store.lease_mode == "serial"
                                         else len(store.request_leases.references)),
                                 lookup_request_id=request_id,
                                 previous_pins=old_pins, lease=store.lease)
                    return result
                finally:
                    store.local.in_lookup = False
                    store.local.lookup_candidates = None
                    store.local.lookup_results = None

        self.worker.lookup = types.MethodType(lookup, self.worker)
        self.worker.lookup_for_request = types.MethodType(lookup, self.worker)

    def _install_scheduler_decision_hook(self):
        # TP1 uni executor puts scheduler and Store worker in one EngineCore
        # process. A zero external allocation means L1 already covers the
        # lookup prefix and no GET will arrive to release that lease.
        module = importlib.import_module(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler")
        cls = module.MooncakeStoreScheduler
        original = cls.get_num_new_matched_tokens
        store = self

        @functools.wraps(original)
        def decide(scheduler, request, num_computed_tokens):
            request_id = str(request.request_id)
            previous_lease = getattr(store.local, "lease_request_id", None)
            store.local.lease_request_id = request_id
            try:
                decision = original(scheduler, request, num_computed_tokens)
            except Exception:
                with store.lock:
                    store.request_leases.release(request_id)
                raise
            finally:
                store.local.lease_request_id = previous_lease
            matched = decision[0]
            if matched is not None:
                with store.lock:
                    released = 0
                    if matched == 0:
                        if store.lease_mode == "request":
                            released = store.request_leases.release(request_id)
                        else:
                            released = len(store.pinned)
                            store.pinned.clear()
                    previous = getattr(store.local, "request_id", None)
                    store.local.request_id = str(request.request_id)
                    try:
                        store._event("scheduler_decision", local_cached_tokens=int(num_computed_tokens),
                                     external_tokens=int(matched), released_pins=released,
                                     lease=store.lease)
                    finally:
                        store.local.request_id = previous
            return decision

        if getattr(original, "_gpu_l2_hook", False):
            raise RuntimeError("GPU L2 scheduler decision hook already installed")
        decide._gpu_l2_hook = True
        cls.get_num_new_matched_tokens = decide
        original_alloc = cls.update_state_after_alloc

        @functools.wraps(original_alloc)
        def after_alloc(scheduler, request, blocks, num_external_tokens):
            try:
                result = original_alloc(scheduler, request, blocks, num_external_tokens)
            except Exception:
                with store.lock:
                    store.request_leases.release(str(request.request_id))
                raise
            if num_external_tokens == 0 and store.lease_mode == "request":
                with store.lock:
                    store.request_leases.release(str(request.request_id))
            return result

        cls.update_state_after_alloc = after_alloc
        original_build = cls.build_connector_meta

        @functools.wraps(original_build)
        def build(scheduler, scheduler_output):
            finished = set(scheduler_output.finished_req_ids)
            preempted = set(scheduler_output.preempted_req_ids or ())
            with store.lock:
                for request_id in finished | preempted:
                    store.request_leases.release(str(request_id))
            return original_build(scheduler, scheduler_output)

        cls.build_connector_meta = build
        self._event("scheduler_decision_hook_installed", requires_uni_executor=True)

    def _install_request_hooks(self):
        # Called before the worker starts these transfer threads.
        module = importlib.import_module(type(self.worker).__module__)
        store = self
        for name in ("KVCacheStoreSendingThread", "KVCacheStoreRecvingThread"):
            cls = getattr(module, name)
            original = cls._handle_request
            if getattr(original, "_gpu_l2_hook", False):
                raise RuntimeError("GPU L2 transfer hook already installed")

            @functools.wraps(original)
            def handler(thread, req_meta, _original=original, _name=name):
                store.local.request_id = str(req_meta.req_id)
                load_spec = getattr(req_meta, "load_spec", None)
                is_load = _name.endswith("RecvingThread")
                if is_load:
                    with store.lock:
                        store.next_load_id += 1
                        store.local.load_id = store.next_load_id
                    store.local.load_get_calls = 0
                    store.local.load_get_hits = 0
                    store.local.load_get_misses = 0
                    store._event("load_begin", token_len=getattr(load_spec, "token_len", None),
                                 vllm_cached_tokens=getattr(load_spec, "vllm_cached_tokens", None))
                error = None
                try:
                    return _original(thread, req_meta)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    if is_load:
                        store._event("load_end", error=error,
                                     get_calls=store.local.load_get_calls,
                                     get_hits=store.local.load_get_hits,
                                     get_misses=store.local.load_get_misses)
                        store.local.load_id = None
                        if store.lease_mode == "request":
                            with store.lock:
                                store.request_leases.release(str(req_meta.req_id))
                    store.local.request_id = None

            handler._gpu_l2_hook = True
            cls._handle_request = handler

    def _validate_vectors(self, addresses, lengths):
        if (len(addresses) != self.num_segments or len(lengths) != self.num_segments
                or sum(int(n) for n in lengths) != self.raw_bytes):
            raise ValueError("variable or incomplete Store object is unsupported")
        first_base, first_len = self.page_templates[0]
        delta = int(addresses[0]) - first_base
        if delta < 0 or delta % first_len:
            raise ValueError("Store pointer is not at a block page boundary")
        block_id = delta // first_len
        if block_id >= self.num_blocks:
            raise ValueError("Store pointer references an out-of-range block")
        spans = []
        for address, length, (base, page_bytes) in zip(addresses, lengths, self.page_templates):
            address, length = int(address), int(length)
            if length != page_bytes or address != base + block_id * page_bytes:
                raise ValueError("Store vector does not exactly match one logical block")
            if not any(start <= address and address + length <= end for start, end in self.regions):
                raise ValueError("Store pointer outside registered GPU KV storage")
            spans.append((address, address + length))
        spans.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
            raise ValueError("Store segments overlap")
        return block_id

    def _descriptors(self, row, addresses, sizes):
        self._validate_vectors(addresses, sizes)
        row[0, :] = addresses
        row[1, :] = sizes
        row[2, 0] = 0
        if self.num_segments > 1:
            np.cumsum(row[1, :-1], out=row[2, 1:])

    def _views(self, slot):
        buf = self.pool[slot]
        return buf[:self.code_bytes], buf[self.code_bytes:].view(torch.float32)

    def batch_is_exist(self, keys):
        with self.lock:
            results = [int(not self.failed and key in self.entries) for key in keys]
            if getattr(self.local, "in_lookup", False):
                if self.local.lookup_candidates is not None:
                    raise ValueError("lookup made multiple existence queries")
                self.local.lookup_candidates = list(keys)
                self.local.lookup_results = list(results)
            return results

    def _reserve(self):
        if self.free:
            return self.free.pop()
        if self.concurrent_no_evict:
            return None
        for key, slot in self.entries.items():
            if key not in self.pinned and not self.request_leases.pinned(key):
                del self.entries[key]
                self.stats["evicted"] += 1
                return slot
        return None

    def _recover(self):
        # Do not publish data from a partially completed GPU operation.
        self.failed = True
        try:
            self.stream.synchronize()
        finally:
            self.entries.clear()
            self.pinned.clear()
            self.request_leases.clear()
            self.free.clear()
            self._event("fatal_gpu_error")

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, replicate_config=None):
        if not (len(keys) == len(addrs) == len(sizes)):
            raise ValueError("unequal PUT arrays")
        with self.lock:
            if self.pool is None or self.failed:
                return [NO_CAPACITY] * len(keys)
            torch.cuda.set_device(self.device)
            start = time.perf_counter_ns()
            self.stats["put_calls"] += 1
            self.stats["put_keys"] += len(keys)
            statuses, inserted, rejected = [], 0, 0
            encode_ms = commit_ms = 0.0
            native_batches = native_blocks = fallback_batches = fallback_blocks = 0
            duplicate_slot_batches = 0
            try:
                for base in range(0, len(keys), self.batch_size):
                    pending = []
                    for index in range(base, min(base + self.batch_size, len(keys))):
                        key, addresses, lengths = keys[index], addrs[index], sizes[index]
                        if key in self.entries:
                            statuses.append(0)
                            self.stats["put_existing"] += 1
                            continue
                        if self.encode_backend == "original":
                            self._descriptors(self.desc_host_np[len(pending)], addresses, lengths)
                        slot = self._reserve()
                        if slot is None:
                            if self.encode_backend == "fused":
                                self._validate_vectors(addresses, lengths)
                            statuses.append(NO_CAPACITY)
                            self.stats["put_rejected"] += 1
                            rejected += 1
                            continue
                        # Reserve in the index while queued so later keys do not
                        # reuse the slot until the stream-ordered prior write.
                        self.entries[key] = slot
                        pending.append((slot, max(map(int, lengths)), addresses, lengths))
                        statuses.append(0)
                        inserted += 1
                    if not pending:
                        continue
                    if self.matched_workspace:
                        self.encode_start_event.record(self.stream)
                    if self.encode_backend == "fused":
                        addresses = [row[2] for row in pending]
                        lengths = [row[3] for row in pending]
                        submitted = self.native_module.encode(
                            self.native_plan, addresses, lengths, 0, len(pending))
                        if submitted is None:
                            native_batches += 1
                            native_blocks += len(pending)
                        elif submitted is NotImplemented:
                            block_ids = [self._validate_vectors(a, n) for a, n in zip(addresses, lengths)]
                            self.fused_encoder.encode(block_ids)
                            fallback_batches += 1
                            fallback_blocks += len(pending)
                        else:
                            raise RuntimeError("unexpected native fused encoder result")
                        self.encode_end_event.record(self.stream)
                        from compact_scatter import commit_payloads
                        slot_ids = [row[0] for row in pending]
                        with torch.cuda.stream(self.stream):
                            duplicate_slot_batches += int(commit_payloads(
                                self.staging, self.pool, self.slot_ids_gpu,
                                self.slot_ids_host, slot_ids, self.slot_bytes))
                        self.commit_end_event.record(self.stream)
                    else:
                        with torch.cuda.stream(self.stream):
                            self.desc_gpu[:len(pending)].copy_(self.desc_host[:len(pending)], non_blocking=True)
                            for index, (slot, max_segment, _, _) in enumerate(pending):
                                copy_segments(self.desc_gpu[index], self.scratch, self.num_segments,
                                              max_segment, scatter=False)
                                codes, scales = self._views(slot)
                                self.codec.quantize_into(self.scratch.view(torch.bfloat16), codes, scales)
                        if self.matched_workspace:
                            self.encode_end_event.record(self.stream)
                            self.commit_end_event.record(self.stream)
                    self.stream.synchronize()
                    if self.matched_workspace:
                        encode_ms += self.encode_start_event.elapsed_time(self.encode_end_event)
                        commit_ms += self.encode_end_event.elapsed_time(self.commit_end_event)
            except Exception:
                self._recover()
                raise
            self.stats["put_inserted"] += inserted
            self._event("put", keys=len(keys), inserted=inserted, rejected=rejected,
                        elapsed_ms=(time.perf_counter_ns()-start)/1e6,
                        encode_backend=self.encode_backend, encoded_blocks=inserted,
                        encode_ms=encode_ms, commit_ms=commit_ms,
                        native_batches=native_batches, native_blocks=native_blocks,
                        fallback_batches=fallback_batches, fallback_blocks=fallback_blocks,
                        duplicate_slot_batches=duplicate_slot_batches,
                        resident=len(self.entries), evicted_total=self.stats["evicted"])
            return statuses

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        if not (len(keys) == len(addrs) == len(sizes)):
            raise ValueError("unequal GET arrays")
        waiting = time.perf_counter_ns()
        with self.lock:
            lock_ms = (time.perf_counter_ns() - waiting) / 1e6
            if self.pool is None or self.failed:
                if getattr(self.local, "load_id", None) is not None:
                    self.local.load_get_calls += 1
                    self.local.load_get_misses += len(keys)
                self._event("get", keys=len(keys), hits=0, misses=len(keys),
                            restored_tokens=0, restored_bytes=0, payload_bytes=0,
                            elapsed_ms=0, lease=self.lease, rejected_failed_store=True)
                return [NOT_FOUND] * len(keys)
            torch.cuda.set_device(self.device)
            start = time.perf_counter_ns()
            self.stats["get_calls"] += 1
            self.stats["get_keys"] += len(keys)
            results, hits = [], 0
            prepare_ms = restore_ms = 0.0
            launches = 0
            try:
                for base in range(0, len(keys), self.batch_size):
                    preparing = time.perf_counter_ns()
                    pending = []
                    for index in range(base, min(base + self.batch_size, len(keys))):
                        key, addresses, lengths = keys[index], addrs[index], sizes[index]
                        slot = self.entries.get(key)
                        if slot is None:
                            results.append(NOT_FOUND)
                            self.stats["get_misses"] += 1
                            continue
                        if self.paged_restore is not None:
                            pending.append((slot, self.paged_restore.block_id(addresses, lengths)))
                        else:
                            self._descriptors(self.desc_host_np[len(pending)], addresses, lengths)
                            pending.append((slot, max(map(int, lengths))))
                        self.entries.move_to_end(key)
                        results.append(self.raw_bytes)
                        hits += 1
                    submitted = time.perf_counter_ns()
                    prepare_ms += (submitted - preparing) / 1e6
                    if not pending:
                        continue
                    with torch.cuda.stream(self.stream):
                        if self.paged_restore is not None:
                            launches += self.paged_restore.restore(
                                self.pool, self.slot_bytes, pending, self.stream)
                        else:
                            self.desc_gpu[:len(pending)].copy_(self.desc_host[:len(pending)], non_blocking=True)
                            for index, (slot, max_segment) in enumerate(pending):
                                codes, scales = self._views(slot)
                                self.codec.dequantize_into(codes, scales, self.scratch.view(torch.bfloat16))
                                copy_segments(self.desc_gpu[index], self.scratch, self.num_segments,
                                              max_segment, scatter=True)
                            launches += 2 * len(pending)
                    # Scheduler must not see GET completion before GPU writes.
                    self.stream.synchronize()
                    restore_ms += (time.perf_counter_ns() - submitted) / 1e6
            except Exception:
                self._recover()
                raise
            self.stats["get_hits"] += hits
            self.stats["get_restored_bytes"] += hits * self.raw_bytes
            self.stats["get_payload_bytes"] += hits * self.slot_bytes
            if getattr(self.local, "load_id", None) is not None:
                self.local.load_get_calls += 1
                self.local.load_get_hits += hits
                self.local.load_get_misses += len(keys)-hits
            released = len(self.pinned) if self.lease_mode == "serial" else 0
            # This configuration disables disk staging, so the worker sends
            # exactly one unsplit GET for the load. The stream is synchronized;
            # the old L2 copies can now be evicted for this request's PUTs.
            if self.lease_mode == "serial":
                self.pinned.clear()
            self._event("get", keys=len(keys), hits=hits, misses=len(keys)-hits,
                        restored_tokens=hits*self.block_tokens,
                        restored_bytes=hits*self.raw_bytes, payload_bytes=hits*self.slot_bytes,
                        elapsed_ms=(time.perf_counter_ns()-start)/1e6, lease=self.lease,
                        restore_backend=self.restore_backend, prepare_ms=prepare_ms,
                        restore_ms=restore_ms, lock_ms=lock_ms, restore_launches=launches,
                        released_pins=released)
            return results

    def remove(self, key, force=False):
        with self.lock:
            if (key in self.pinned or self.request_leases.pinned(key)) and not force:
                return NO_CAPACITY
            slot = self.entries.pop(key, None)
            if slot is None:
                return NOT_FOUND
            self.pinned.discard(key)
            self.free.append(slot)
            return 0

    def batch_remove(self, keys, force=False):
        return [self.remove(key, force=force) for key in keys]

    def remove_all(self, force=False):
        with self.lock:
            if (self.pinned or self.request_leases.references) and not force:
                return NO_CAPACITY
            self.entries.clear()
            self.pinned.clear()
            self.request_leases.clear()
            if self.pool is not None:
                self.free = list(reversed(range(self.pool.shape[0])))
            self._event("reset")
            return 0

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.stream is not None:
                self.stream.synchronize()
            self._event("close", **self.stats, resident=len(self.entries),
                        active_request_leases=len(self.request_leases.requests),
                        pinned_keys=len(self.request_leases.references))
            self.entries.clear()
            self.pinned.clear()
            self.request_leases.clear()
            self.registered.clear()
            self.native_plan = self.native_module = None
            if self.fused_encoder is not None:
                self.fused_encoder.close()
                self.fused_encoder = None
            self.desc_host_np = None
            self.staging = self.slot_ids_host = self.slot_ids_gpu = self.matched_page_bases = None
            self.paged_restore = None
            self.encode_start_event = self.encode_end_event = self.commit_end_event = None
            self.pool = self.scratch = self.desc_gpu = self.desc_host = self.stream = None
            self._underlying.close()


class GPUResidentAdapter:
    def __init__(self, store, extra_config):
        config = extra_config.get("gpu_l2")
        if not isinstance(config, dict):
            raise ValueError("kv_connector_extra_config.gpu_l2 is required")
        if config.get("lease_mode", "serial") == "request" and extra_config.get("lookup_async", False):
            raise ValueError("request leases require synchronous scheduler lookup")
        self.store = GPUResidentStore(store, config)

    def initialize_worker(self, worker):
        if worker._capacity_only:
            raise ValueError("GPU L2 requires kv_both")
        return self.store

    def register_kv_caches(self, worker, kv_caches):
        self.store.bind(worker, kv_caches)

    def close(self):
        # Worker.close subsequently closes the Store wrapper.
        pass


def create_store_adapter(store, extra_config):
    return GPUResidentAdapter(store, extra_config)
