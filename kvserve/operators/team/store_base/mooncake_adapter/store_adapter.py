"""KVServe compression behind the vLLM 0.28.1 MooncakeStoreConnector.

The same worker/adapter coordinates independent GPU codecs with a native
Mooncake memory owner or a task-owned local NVMe O_DIRECT payload backend.
The scheduler and registered KV page lifetime remain owned by vLLM.
"""
from __future__ import annotations

import functools
import ctypes
import hashlib
import json
import importlib
import logging
import os
import threading
import time

import numpy as np
import torch

from cpu_reference import verify_int4, verify_raw
from diagnostics import StoreDiagnostics
from gather_scatter import copy_segments
# Descriptor checks are reused from the historical codec prototype; this does
# NOT activate or allocate its GPU L2 cache.
from gpu_l2_adapter import GPUResidentStore

LOG = logging.getLogger(__name__)
NOT_FOUND = -704
BAD_PAYLOAD = -1


def event(path, kind, **fields):
    """Record Store/SSD events without mislabeling them as GPU L2."""
    record = dict(event=kind, monotonic_ns=time.monotonic_ns(),
                  wall_ns=time.time_ns(), pid=os.getpid(), **fields)
    line = json.dumps(record, sort_keys=True, separators=(',', ':')) + "\n"
    if path:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode('utf-8'))
        finally:
            os.close(fd)
    LOG.warning('KVSERVE_STORE %s', line.rstrip())


def _fused_geometry_supported(page_templates, raw_bytes):
    """The currently GPU-verified fused layout is Qwen3-8B TP1 LBNHC."""
    page_bytes = 256 * 1024
    return (len(page_templates) == 36 and raw_bytes == 36 * page_bytes
            and all(size == page_bytes and base > 0 and base % 4 == 0
                    for base, size in page_templates))


def _fatal_report(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            self._event("fatal_error", operation=method.__name__,
                        error=f"{type(exc).__name__}: {exc}")
            if getattr(self.local, "load_id", None) is not None:
                self.local.get_misses += 1
            raise
    return wrapped


class MooncakeGPUStore(StoreDiagnostics):
    # Reuse the GPU-L2 prototype's validated exact-page descriptor checks.
    _validate_vectors = GPUResidentStore._validate_vectors
    _descriptors = GPUResidentStore._descriptors

    def __init__(self, underlying, config):
        self._underlying = underlying
        self.ssd_backend = None
        self.mode = config["format"]
        profile_names = {"int4": "int4-g128", "int8": "int8-g128",
                         "mixhq4": "hadamard-mixhq4-bitpack4",
                         "mixhq4plain": "mixhq4-bitpack4"}
        self.operator_profile = None
        if self.mode != "raw":
            from kvserve_v1.compression.runtime.dcu.profiles import resolve_profile
            selected = resolve_profile(config.get("operator_profile") or profile_names.get(self.mode))
            if selected.name != profile_names.get(self.mode):
                raise ValueError("Store operator profile and payload format disagree")
            self.operator_profile = selected
        if self.mode not in ("raw", "int4", "int8", "mixhq4", "mixhq4plain"):
            raise ValueError("Unsupported KVServe Store compression format")
        self.batch_size = int(config.get("batch_size", 8))
        self.proof_limit = int(config.get("proof_objects", 1))
        if self.mode not in ("raw", "int4") and self.proof_limit:
            raise ValueError("CPU payload proof is available only for raw and INT4; set proof_objects=0")
        self.trace_requests = config.get("trace_requests", True)
        if not isinstance(self.trace_requests, bool):
            raise ValueError("trace_requests must be a boolean")
        if not 1 <= self.batch_size <= 32 or self.proof_limit < 0:
            raise ValueError("invalid batch size or proof limit")
        self.requested_encode_backend = config.get("encode_backend", "original")
        if self.mode not in ("raw", "int4") and self.requested_encode_backend != "fused":
            raise ValueError("The selected codec requires the KVServe paged runtime")
        if self.requested_encode_backend not in ("original", "fused"):
            raise ValueError("encode_backend must be original or fused")
        if self.mode == "raw" and self.requested_encode_backend != "original":
            raise ValueError("raw mode requires original encode backend")
        self.requested_restore_backend = config.get("restore_backend", "original")
        self.get_batch_size = int(config.get("get_batch_size") or self.batch_size)
        self.group_get_by_owner = config.get("group_get_by_owner", False)
        self.get_destination = config.get("get_destination", "device")
        if self.mode not in ("raw", "int4") and self.requested_restore_backend != "paged":
            raise ValueError("The selected codec requires paged KVServe restoration")
        if (self.requested_restore_backend not in ("original", "paged")
                or not 1 <= self.get_batch_size <= 32
                or not isinstance(self.group_get_by_owner, bool)
                or self.group_get_by_owner and self.requested_restore_backend != "paged"
                or self.get_destination not in ("device", "pinned_host")
                or self.get_destination == "pinned_host" and (
                    self.mode == "raw" or self.requested_restore_backend != "paged")
                or self.mode == "raw" and self.requested_restore_backend != "original"
                or self.requested_restore_backend == "original" and self.get_batch_size != self.batch_size):
            raise ValueError("invalid Store restore backend or GET batch")
        self.paged_restore = None
        self.native_submit_requested = config.get("native_submit", False)
        if not isinstance(self.native_submit_requested, bool):
            raise ValueError("native_submit must be a boolean")
        if self.native_submit_requested and (self.mode != "int4" or self.requested_encode_backend != "fused"):
            raise ValueError("native_submit requires fused INT4 encoding")
        self.encode_backend = "original"
        self.fused_encoder = None
        self.fused_vectors = None
        self.fused_lengths = None
        self.native_module = self.native_plan = None
        self.path = config.get("event_log")
        self.trace_begin = self.trace_end = None
        if os.getenv("SCNET_MOONCAKE_TRACE"):
            library = ctypes.CDLL(None)
            self.trace_begin = library.scnet_get_trace_begin
            self.trace_end = library.scnet_get_trace_end
            for marker in (self.trace_begin, self.trace_end):
                marker.argtypes = ()
                marker.restype = ctypes.c_uint64
        self.codec = (importlib.import_module(config.get("codec_module", "int4_codec"))
                      if self.mode == "int4" else None)
        self.expected_endpoint = config.get("expected_provider_endpoint")
        if config.get("storage_backend", "mooncake_memory") == "local_ssd":
            from local_ssd.ssd_backend import DirectSSDBackend
            self.ssd_backend = DirectSSDBackend(
                underlying, config["ssd_directory"], config.get("ssd_max_bytes", 48 << 30)
            )
            self._underlying = self.ssd_backend
            self.expected_endpoint = None
        elif config.get("storage_backend", "mooncake_memory") != "mooncake_memory":
            raise ValueError("unsupported Mooncake Store payload backend")
        self.route_verified = False
        self.lock = threading.RLock()
        self.local = threading.local()
        self.registered = {}
        self.proofs = {}
        self.wire = self.scratch = self.desc_gpu = self.desc_host = self.stream = None
        self.wire_ptr = None
        self.wire_registered = False
        self.host_wire = self.h2d_events = None
        self.host_wire_registered = False
        self.worker = self.device = None
        self.closed = False
        self.load_id = 0

    def __getattr__(self, name):
        return getattr(self._underlying, name)

    def _event(self, kind, **fields):
        event(self.path, kind,
              backend="local_nvme_odirect" if self.ssd_backend is not None else "real_mooncake_store",
              wire_format=self.mode,
              request_id=getattr(self.local, "request_id", None),
              load_id=getattr(self.local, "load_id", None), **fields)

    def register_buffer(self, address, length):
        address, length = int(address), int(length)
        if address <= 0 or length <= 0:
            raise ValueError("invalid GPU registration")
        with self.lock:
            previous = self.registered.get(address)
            if previous is not None:
                if previous != length:
                    raise ValueError("conflicting GPU registration")
                return 0
            status = int(self._underlying.register_buffer(address, length))
            if status == 0:
                self.registered[address] = length
            return status

    def unregister_buffer(self, address):
        with self.lock:
            address = int(address)
            if address not in self.registered:
                return NOT_FOUND
            status = int(self._underlying.unregister_buffer(address))
            if status == 0:
                del self.registered[address]
            return status

    def bind(self, worker, kv_caches):
        if worker.tp_size != 1 or len(worker.token_dbs) != 1:
            raise ValueError("requires TP1 and one KV group")
        group = worker._kv_cache_groups[0]
        if type(group.kv_cache_spec).__name__ != "FullAttentionSpec":
            raise ValueError("requires one FullAttentionSpec")
        layout = worker.cache_config.get_resolved_kv_cache_layout()
        if not layout.is_layer_compact or not layout.is_block_compact:
            raise ValueError("requires layer/block-compact KV layout")
        db = worker.token_dbs[0]
        if (type(db.store_layout).__name__ != "RankLocalStoreLayout"
                or db.block_size != db.hash_block_size or len(db.store_layout.local_shard_ids) != 1):
            raise ValueError("requires rank-local full-block Store layout")
        tensors = list(kv_caches.values())
        if not tensors or any(not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16
                              or t.device.type != "cuda" for t in tensors):
            raise ValueError("requires BF16 GPU KV cache tensors")
        if len({t.device for t in tensors}) != 1:
            raise ValueError("requires exactly one GPU")
        self.worker, self.device = worker, tensors[0].device
        self.num_blocks, self.block_tokens = worker.num_blocks, db.block_size
        torch.cuda.set_device(self.device)
        storages, pages, tensor_by_base = {}, {}, {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            base, length = int(storage.data_ptr()), int(storage.nbytes())
            if base in storages and storages[base] != length:
                raise ValueError("inconsistent storage size")
            storages[base] = length
            if tensor.shape[0] != self.num_blocks:
                raise ValueError("split kernel and manager blocks unsupported")
            expected = 1
            for stride, extent in sorted((int(s), int(n)) for s, n in
                                         zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1):
                if stride != expected:
                    raise ValueError("non-dense KV block")
                expected *= extent
            page_bytes = expected * tensor.element_size()
            if int(tensor.stride(0)) * tensor.element_size() != page_bytes:
                raise ValueError("KV stride differs from page size")
            if tensor.ndim != 5 or tensor.shape[1] != 2 or int(tensor.stride(1))*tensor.element_size() != page_bytes//2:
                raise ValueError("requires HCU [B,2,N,H,C] K/V pages")
            page_base = int(tensor.data_ptr())
            if page_base in pages and pages[page_base] != page_bytes:
                raise ValueError("conflicting page sizes")
            pages[page_base] = page_bytes
            tensor_by_base[page_base] = tensor
        if storages != self.registered:
            raise ValueError("KV storage registrations mismatch")
        self.regions = sorted((base, base + length) for base, length in storages.items())
        full_layers = sorted((base, base + self.num_blocks*size) for base, size in pages.items())
        if (any(end > next_start for (_, end), (next_start, _) in zip(full_layers, full_layers[1:]))
                or any(not any(start <= a and b <= end for start, end in self.regions)
                       for a, b in full_layers)):
            raise ValueError("KV layers overlap or exceed registered storage")
        addresses, sizes = db.prepare_value_for_block(0)
        self.page_templates = [(int(a), int(n)) for a, n in zip(addresses, sizes)]
        if len(set(self.page_templates)) != len(self.page_templates) or set(self.page_templates) != set(pages.items()):
            raise ValueError("Store descriptors do not match exact pages")
        self.tensor_pages = [tensor_by_base[base] for base, _ in self.page_templates]
        self.num_segments = len(sizes)
        self.raw_bytes = sum(int(n) for n in sizes)
        if self.raw_bytes <= 0 or self.raw_bytes % 256 or self.num_blocks < 3:
            raise ValueError("invalid full-block size")
        for block in (0, 1, self.num_blocks-1):
            a, n = db.prepare_value_for_block(block)
            if self._validate_vectors(a, n) != block:
                raise ValueError("invalid Store address geometry")
        self.code_bytes = (self.raw_bytes * self.operator_profile.bits // 16
                           if self.operator_profile is not None else self.raw_bytes)
        self.payload_bytes = (self.operator_profile.payload_bytes(self.raw_bytes)
                              if self.operator_profile is not None else self.raw_bytes)
        self.get_stride = (self.raw_bytes if self.get_destination == "device"
                           and self.get_batch_size <= self.batch_size else self.payload_bytes)
        # Equal GPU workspace in raw and INT4 arms: each slot is raw-sized.
        self.wire = torch.empty((self.batch_size, self.raw_bytes), dtype=torch.uint8, device=self.device)
        self.scratch = torch.empty(self.raw_bytes, dtype=torch.uint8, device=self.device)
        self.desc_gpu = torch.empty((self.batch_size, 3, self.num_segments), dtype=torch.int64, device=self.device)
        self.desc_host = torch.empty((self.batch_size, 3, self.num_segments), dtype=torch.int64, pin_memory=True)
        self.desc_host_np = self.desc_host.numpy()
        self.stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        # Equal-sized workspace is actually touched in both comparison arms.
        with torch.cuda.stream(self.stream):
            self.wire.zero_()
            self.scratch.zero_()
            self.desc_gpu.zero_()
        self.stream.synchronize()
        self.wire_ptr = int(self.wire.data_ptr())
        status = int(self._underlying.register_buffer(self.wire_ptr, self.wire.numel()))
        if status != 0:
            raise RuntimeError(f"Mooncake wire GPU registration failed: {status}")
        self.wire_registered = True
        self.get_buffer = self.wire.view(-1)
        if self.get_destination == "pinned_host":
            host_bytes = self.get_batch_size * self.payload_bytes
            self.host_wire = torch.zeros(host_bytes, dtype=torch.uint8, pin_memory=True)
            status = int(self._underlying.register_buffer(self.host_wire.data_ptr(), host_bytes))
            if status != 0:
                raise RuntimeError(f"Mooncake pinned host registration failed: {status}")
            self.host_wire_registered = True
            self.get_buffer = self.host_wire
            if self.trace_begin is not None:
                self.h2d_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for marker in self.h2d_events:
                    marker.record(self.stream)
                self.stream.synchronize()
        self.get_ptr = self.get_buffer.data_ptr()
        # Only page geometries validated by the fused prototype enter its fast
        # path. Unsupported supported-worker layouts retain the original codec.
        # Initialization failures on a supported geometry remain fatal.
        if self.mode == "int4" and self.requested_encode_backend == "fused":
            device_arch = getattr(torch.cuda.get_device_properties(self.device), "gcnArchName", "")
            if (self.batch_size <= 16 and self.num_blocks <= 32768
                    and device_arch.startswith("gfx936")
                    and _fused_geometry_supported(self.page_templates, self.raw_bytes)):
                from mooncake_fused_encode import FusedInt4Encoder
                self.fused_encoder = FusedInt4Encoder(
                    self.page_templates, self.num_blocks, self.wire,
                    self.stream, self.batch_size, tensor_pages=self.tensor_pages)
                self.fused_encoder.warmup()
                self._prepare_fused_vectors()
                self.encode_backend = "fused"
                if self.native_submit_requested:
                    self.native_module = importlib.import_module("scnet_native_submit")
                    fixed = self.fused_encoder.plans[1]
                    self.native_plan = self.native_module.make_plan(
                        self.fused_vectors, self.fused_lengths, self.fused_encoder,
                        self.page_templates[0][0], self.fused_encoder.page_bytes,
                        self.num_blocks, self.batch_size, self.fused_encoder.kernel.function,
                        self.stream.cuda_stream, self.fused_encoder.page_bases.data_ptr(),
                        self.wire_ptr, fixed.grid_x, self.num_segments,
                        fixed.block_threads, fixed.shared)
        if self.requested_restore_backend == "paged":
            from paged_int4_restore import PagedInt4Restore
            if (not _fused_geometry_supported(self.page_templates, self.raw_bytes)
                    or not torch.cuda.get_device_properties(self.device).gcnArchName.startswith("gfx936")
                    or self.get_batch_size * self.get_stride > self.wire.numel()):
                raise ValueError("unsupported paged Store restore geometry or GET batch")
            with torch.cuda.stream(self.stream):
                bases = (self.fused_encoder.page_bases if self.fused_encoder is not None
                         else torch.tensor([base for base, _ in self.page_templates],
                                           dtype=torch.int64, device=self.device))
                self.paged_restore = PagedInt4Restore(
                    self.page_templates, self.num_blocks, bases, self.desc_host, self.desc_gpu,
                    vectors=self.fused_vectors)
                self.paged_restore.warmup(self.wire, self.get_stride)
            self.stream.synchronize()
        if self.trace_requests:
            self._install_hooks()
        fused_page_base_bytes = (self.num_segments * 8 if self.encode_backend == "fused" else 0)
        if self.paged_restore is not None and self.fused_encoder is None:
            fused_page_base_bytes = self.num_segments * 8
        if self.ssd_backend is not None:
            self.ssd_backend.bind(self)
        self._event("bound", layout=layout.name, active_bf16_bytes=sum(storages.values()),
                    raw_object_bytes=self.raw_bytes, wire_object_bytes=self.payload_bytes,
                    codes_bytes=self.code_bytes if self.mode == "int4" else None,
                    scales_bytes=self.raw_bytes//64 if self.mode == "int4" else None,
                    workspace_bytes=self.raw_bytes*(self.batch_size+1)+self.desc_gpu.numel()*8+fused_page_base_bytes,
                    fused_page_base_device_bytes=fused_page_base_bytes,
                    fused_host_vector_count=len(self.fused_vectors) if self.fused_vectors is not None else 0,
                    workspace_is_equal_across_arms=not fused_page_base_bytes, block_tokens=self.block_tokens,
                    segments=self.num_segments, batch_size=self.batch_size,
                    proof_objects_limit=self.proof_limit,
                    requested_encode_backend=self.requested_encode_backend,
                    encode_backend=self.encode_backend,
                    restore_backend=self.requested_restore_backend, get_batch_size=self.get_batch_size,
                    get_stride_bytes=self.get_stride,
                    group_get_by_owner=self.group_get_by_owner,
                    get_destination=self.get_destination,
                    pinned_host_bytes=self.host_wire.numel() if self.host_wire is not None else 0,
                    native_submit_requested=self.native_submit_requested,
                    native_submit_active=self.native_plan is not None)


    def _views(self, slot):
        wire = self.wire[slot, :self.payload_bytes]
        return wire[:self.code_bytes], wire[self.code_bytes:].view(torch.float32)

    def _prepare_fused_vectors(self):
        # The immutable table is built only after bind has verified each full
        # layer range and checked that all fused pages have the same size.
        self.fused_lengths = tuple(size for _, size in self.page_templates)
        self.fused_vectors = tuple(
            tuple(base + block * size for base, size in self.page_templates)
            for block in range(self.num_blocks)
        )

    def _fused_block_id(self, addresses, lengths):
        """Validate one block using the complete layer ranges checked at bind."""
        if len(addresses) != self.num_segments or len(lengths) != self.num_segments:
            raise ValueError("variable or incomplete Store object is unsupported")
        first_base, page_bytes = self.page_templates[0]
        delta = int(addresses[0]) - first_base
        if delta < 0 or delta % page_bytes:
            raise ValueError("Store pointer is not at a block page boundary")
        block_id = delta // page_bytes
        if block_id >= self.num_blocks:
            raise ValueError("Store pointer references an out-of-range block")
        if (tuple(lengths) != self.fused_lengths
                or tuple(addresses) != self.fused_vectors[block_id]):
            raise ValueError("Store vector does not exactly match one logical block")
        # bind() has checked that the entire [base, base+num_blocks*page_bytes)
        # range for every layer lies in a registered region and is disjoint.
        return block_id





    @_fatal_report
    def batch_is_exist(self, keys):
        with self.lock:
            started = time.perf_counter_ns()
            values = [int(x) for x in self._underlying.batch_is_exist(keys)]
            if len(values) != len(keys):
                raise RuntimeError("Mooncake exists returned wrong result count")
            if any(x not in (0, 1) for x in values):
                raise RuntimeError(f"Mooncake exists returned non-boolean status: {sorted(set(values))}")
            self._event("exists", keys=len(keys), hits=sum(values), misses=len(keys)-sum(values),
                        underlying_ms=(time.perf_counter_ns()-started)/1e6)
            return values

    @_fatal_report
    def batch_put_from_multi_buffers(self, keys, addrs, sizes, replicate_config=None):
        if not (len(keys) == len(addrs) == len(sizes)):
            raise ValueError("unequal PUT arrays")
        if not keys:
            return []
        with self.lock:
            torch.cuda.set_device(self.device)
            # The final object of this PUT call was observed in rawsmoke2 to
            # be read by the actual model. It is also the last in its batch,
            # so the original source remains in scratch after quantization.
            proof_index = len(keys)-1 if len(self.proofs) < self.proof_limit else -1
            proof_raw = None
            if self.mode == "raw":
                for addresses, lengths in zip(addrs, sizes):
                    self._validate_vectors(addresses, lengths)
                if proof_index >= 0:
                    _, proof_raw = self._gather_one(addrs[proof_index], sizes[proof_index])
                if getattr(replicate_config, "group_ids", None):
                    raise ValueError("controlled batching does not split group-id replicate config")
                results = []
                for base in range(0, len(keys), self.batch_size):
                    limit = min(base+self.batch_size, len(keys))
                    started = time.perf_counter_ns()
                    result = list(self._underlying.batch_put_from_multi_buffers(
                        keys[base:limit], addrs[base:limit], sizes[base:limit], replicate_config))
                    torch.cuda.synchronize(self.device)
                    if len(result) != limit-base:
                        raise RuntimeError("Mooncake raw PUT result count mismatch")
                    self._event("put", keys=limit-base, ok=sum(int(x) == 0 for x in result),
                                raw_bytes=(limit-base)*self.raw_bytes, payload_bytes=(limit-base)*self.raw_bytes,
                                underlying_ms=(time.perf_counter_ns()-started)/1e6,
                                raw_native_passthrough=True, controlled_batching=True,
                                object_keys=list(keys[base:limit]), statuses=[int(x) for x in result])
                    first = next((i for i, x in enumerate(result) if int(x) == 0), None)
                    if first is not None:
                        self._verify_provider(keys[base+first])
                    if base <= proof_index < limit and int(result[proof_index-base]) == 0:
                        self._verify_store_payload(keys[proof_index], 0, proof_raw)
                        self.proofs[keys[proof_index]] = (proof_raw, proof_raw)
                    results.extend(int(x) for x in result)
                return results
            if getattr(replicate_config, "group_ids", None):
                raise ValueError("INT4 prototype does not split group-id replicate config")
            results = []
            for base in range(0, len(keys), self.batch_size):
                limit = min(base+self.batch_size, len(keys))
                encode_started = time.perf_counter_ns()
                native_status = "disabled"
                validated = None
                if self.encode_backend == "fused":
                    if self.native_plan is not None:
                        result = self.native_module.encode(self.native_plan, addrs, sizes, base, limit)
                        if result is None:
                            native_status = "native"
                        elif result is NotImplemented:
                            native_status = "python_fallback"
                        else:
                            raise RuntimeError("unexpected native encoder result")
                    if native_status != "native":
                        blocks = [self._fused_block_id(addrs[index], sizes[index])
                                  for index in range(base, limit)]
                        validated = time.perf_counter_ns()
                        # The encoder's HIP plan explicitly submits to self.stream.
                        self.fused_encoder.encode(blocks)
                else:
                    for index in range(base, limit):
                        self._descriptors(self.desc_host_np[index-base], addrs[index], sizes[index])
                    validated = time.perf_counter_ns()
                    with torch.cuda.stream(self.stream):
                        self.desc_gpu[:limit-base].copy_(self.desc_host[:limit-base], non_blocking=True)
                        for index in range(base, limit):
                            slot = index-base
                            copy_segments(self.desc_gpu[slot], self.scratch, self.num_segments,
                                          max(map(int, sizes[index])), scatter=False)
                            codes, scales = self._views(slot)
                            self.codec.quantize_into(self.scratch.view(torch.bfloat16), codes, scales)
                submitted = time.perf_counter_ns()
                self.stream.synchronize()
                completed = time.perf_counter_ns()
                encode_ms = (completed-encode_started)/1e6
                if base <= proof_index < limit:
                    if self.encode_backend == "fused":
                        _, proof_raw = self._gather_one(addrs[proof_index], sizes[proof_index])
                        proof_payload = self.wire[proof_index-base, :self.payload_bytes].cpu().numpy().tobytes()
                        codes, scales = self._views(proof_index-base)
                        with torch.cuda.stream(self.stream):
                            self.codec.quantize_into(self.scratch.view(torch.bfloat16), codes, scales)
                        self.stream.synchronize()
                        original_payload = self.wire[proof_index-base, :self.payload_bytes].cpu().numpy().tobytes()
                        exact = original_payload == proof_payload
                        self._event("diagnostic_fused_encode", exact_original_gpu_payload=exact,
                                    fused_payload_sha256=hashlib.sha256(proof_payload).hexdigest(),
                                    original_payload_sha256=hashlib.sha256(original_payload).hexdigest())
                        if not exact:
                            raise RuntimeError("fused and original GPU INT4 payloads differ")
                    else:
                        # The selected object is last in its chunk.
                        proof_raw = self.scratch.cpu().numpy().tobytes()
                        proof_payload = self.wire[proof_index-base, :self.payload_bytes].cpu().numpy().tobytes()
                started = time.perf_counter_ns()
                output = list(self._underlying.batch_put_from_multi_buffers(
                    keys[base:limit], [[self.wire_ptr+i*self.raw_bytes] for i in range(limit-base)],
                    [[self.payload_bytes] for _ in range(limit-base)], replicate_config))
                torch.cuda.synchronize(self.device)
                if len(output) != limit-base:
                    raise RuntimeError("Mooncake INT4 PUT result count mismatch")
                self._event("put", keys=limit-base, ok=sum(int(x) == 0 for x in output),
                            raw_bytes=(limit-base)*self.raw_bytes,
                            payload_bytes=(limit-base)*self.payload_bytes,
                            encode_gather_ms=encode_ms, underlying_ms=(time.perf_counter_ns()-started)/1e6,
                            encode_validate_ms=(validated-encode_started)/1e6 if validated is not None else None,
                            encode_submit_ms=(submitted-validated)/1e6 if validated is not None else None,
                            encode_validate_submit_ms=(submitted-encode_started)/1e6,
                            encode_wait_ms=(completed-submitted)/1e6,
                            encode_backend=self.encode_backend,
                            native_submit=native_status,
                            raw_native_passthrough=False, object_keys=list(keys[base:limit]),
                            statuses=[int(x) for x in output])
                first = next((i for i, x in enumerate(output) if int(x) == 0), None)
                if first is not None:
                    self._verify_provider(keys[base+first])
                results.extend(int(x) for x in output)
                if base <= proof_index < limit and int(output[proof_index-base]) == 0:
                    self._verify_store_payload(keys[proof_index], proof_index-base, proof_payload)
                    self.proofs[keys[proof_index]] = (proof_raw, proof_payload)
            return results

    @_fatal_report
    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        if not (len(keys) == len(addrs) == len(sizes)):
            raise ValueError("unequal GET arrays")
        waiting = time.perf_counter_ns()
        with self.lock:
            lock_ms = (time.perf_counter_ns() - waiting) / 1e6
            torch.cuda.set_device(self.device)
            if getattr(self.local, "load_id", None) is not None:
                self.local.get_calls += 1
            results = []
            stride = self.get_stride
            for base in range(0, len(keys), self.get_batch_size):
                limit = min(base + self.get_batch_size, len(keys))
                validating = time.perf_counter_ns()
                validate = (self.paged_restore.block_id if self.paged_restore is not None
                            else self._validate_vectors)
                target_blocks = [validate(addrs[index], sizes[index]) for index in range(base, limit)]
                if self.mode == "raw":
                    buffers, lengths = addrs[base:limit], sizes[base:limit]
                    transfer_options = {}
                else:
                    buffers = [[self.get_ptr+i*stride] for i in range(limit-base)]
                    lengths = [[self.payload_bytes] for _ in range(limit-base)]
                    transfer_options = {"prefer_alloc_in_same_node": True} if self.group_get_by_owner else {}
                batch_keys = keys[base:limit]
                trace_seq = self.trace_begin() if self.trace_begin is not None else None
                if trace_seq == 0:
                    raise RuntimeError("cannot open native Mooncake GET trace")
                started = time.perf_counter_ns()
                try:
                    output = list(self._underlying.batch_get_into_multi_buffers(
                        batch_keys, buffers, lengths, **transfer_options))
                    api_return = time.perf_counter_ns()
                finally:
                    if trace_seq is not None and self.trace_end() != trace_seq:
                        raise RuntimeError("mismatched native GET trace marker")
                if self.host_wire is None:
                    torch.cuda.synchronize(self.device)
                completed = time.perf_counter_ns()
                rpc_ms = (completed-started)/1e6
                if len(output) != limit-base:
                    raise RuntimeError("Mooncake GET result count mismatch")
                hits = [int(value) == self.payload_bytes for value in output]
                proof_payloads = {}
                for i, index in enumerate(range(base, limit)):
                    if hits[i] and keys[index] in self.proofs:
                        actual = (self.proofs[keys[index]][0] if self.mode == "raw" else
                                  self.get_buffer[i*stride:i*stride+self.payload_bytes].cpu().numpy().tobytes())
                        if actual != self.proofs[keys[index]][1]:
                            raise RuntimeError("actual Mooncake GET payload bytes differ from saved bytes")
                        proof_payloads[index] = actual
                restore_start = time.perf_counter_ns()
                h2d_bytes = 0
                h2d_gpu_ms = None
                if self.paged_restore is not None:
                    entries = [(slot, target) for slot, target in enumerate(target_blocks) if hits[slot]]
                    with torch.cuda.stream(self.stream):
                        if entries and self.host_wire is not None:
                            # TCP finishes writing host memory before GET returns.
                            # One ordered DMA makes all valid payloads visible
                            # to the fused restore on this same private stream.
                            h2d_bytes = (limit-base) * self.payload_bytes
                            if self.h2d_events is not None:
                                self.h2d_events[0].record(self.stream)
                            self.wire.view(-1)[:h2d_bytes].copy_(
                                self.host_wire[:h2d_bytes], non_blocking=True)
                            if self.h2d_events is not None:
                                self.h2d_events[1].record(self.stream)
                        self.paged_restore.restore(self.wire, stride, entries, self.stream)
                    if entries:
                        self.stream.synchronize()
                    if h2d_bytes and self.h2d_events is not None:
                        h2d_gpu_ms = self.h2d_events[0].elapsed_time(self.h2d_events[1])
                elif self.mode == "int4":
                    for index in range(base, limit):
                        self._descriptors(self.desc_host_np[index-base], addrs[index], sizes[index])
                    with torch.cuda.stream(self.stream):
                        self.desc_gpu[:limit-base].copy_(self.desc_host[:limit-base], non_blocking=True)
                        for index in range(base, limit):
                            slot = index-base
                            if not hits[slot]:
                                continue
                            codes, scales = self._views(slot)
                            self.codec.dequantize_into(codes, scales, self.scratch.view(torch.bfloat16))
                            copy_segments(self.desc_gpu[slot], self.scratch, self.num_segments,
                                          max(map(int, sizes[index])), scatter=True)
                    self.stream.synchronize()
                restore_ms = (time.perf_counter_ns()-restore_start)/1e6
                for index, payload in proof_payloads.items():
                    block, restored = self._gather_one(addrs[index], sizes[index])
                    raw = self.proofs[keys[index]][0]
                    report, reference = (verify_raw(raw, restored, restored) if self.mode == "raw"
                                         else verify_int4(raw, payload, restored))
                    independent = self._target_matches(block, reference)
                    self._event("diagnostic_restored_bytes", cpu_reference=report,
                                independent_tensor_bytes_equal=independent,
                                source_sha256=hashlib.sha256(raw).hexdigest(),
                                restored_sha256=hashlib.sha256(restored).hexdigest())
                    if not independent:
                        raise RuntimeError("independent target KV tensor readback mismatch")
                misses = len(hits)-sum(hits)
                if getattr(self.local, "load_id", None) is not None:
                    self.local.get_misses += misses
                results.extend(self.raw_bytes if hit else BAD_PAYLOAD for hit in hits)
                self._event("get", keys=len(hits), hits=sum(hits), misses=misses,
                            restored_tokens=sum(hits)*self.block_tokens,
                            returned_payload_bytes=sum(int(v) for v in output if int(v) > 0),
                            expected_payload_bytes=self.payload_bytes, underlying_ms=rpc_ms,
                            api_ms=(api_return-started)/1e6, device_fence_ms=(completed-api_return)/1e6,
                            trace_seq=trace_seq, api_start_ns=started, api_end_ns=api_return,
                            restore_start_ns=restore_start,
                            validate_ms=(started-validating)/1e6, lock_ms=lock_ms,
                            restore_backend=self.requested_restore_backend,
                            group_get_by_owner=self.group_get_by_owner,
                            get_destination=self.get_destination,
                            h2d_bytes=h2d_bytes, h2d_gpu_ms=h2d_gpu_ms,
                            restore_ms=restore_ms, raw_native_passthrough=self.mode == "raw",
                            controlled_batching=True)
                lock_ms = 0.0
            return results

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            try:
                if self.stream is not None:
                    self.stream.synchronize()
                self.native_plan = self.native_module = None
                self.paged_restore = None
                if self.fused_encoder is not None:
                    self.fused_encoder.close()
                    self.fused_encoder = None
                if self.wire_registered:
                    self._underlying.unregister_buffer(self.wire_ptr)
                    self.wire_registered = False
                if self.host_wire_registered:
                    self._underlying.unregister_buffer(self.host_wire.data_ptr())
                    self.host_wire_registered = False
                self._event("close", saved_cpu_proofs=len(self.proofs))
            finally:
                self.proofs.clear()
                self.native_plan = self.native_module = None
                self.fused_vectors = None
                self.fused_lengths = None
                self.desc_host_np = None
                self.get_buffer = self.host_wire = self.h2d_events = None
                self.wire = self.scratch = self.desc_gpu = self.desc_host = self.stream = None
                self._underlying.close()


class Adapter:
    def __init__(self, store, extra_config):
        config = extra_config.get("kvserve_compression", extra_config.get("gpu_store_int4"))
        if not isinstance(config, dict):
            raise ValueError("kvserve_compression config is required")
        prefix = str(extra_config.get("cache_prefix", ""))
        expected = {"raw": "raw-v1-", "int4": "int4-g128-v1-",
                    "int8": "int8-g128-v1-",
                    "mixhq4": "hadamard-mixhq4-bitpack4-v1-",
                    "mixhq4plain": "mixhq4-bitpack4-v1-"}.get(config.get("format"))
        if expected is None:
            raise ValueError("Unsupported Store compression profile")
        if not prefix.startswith(expected):
            raise ValueError(f"cache_prefix must start with {expected!r}")
        self.store = MooncakeGPUStore(store, config)

    def initialize_worker(self, worker):
        if worker._capacity_only:
            raise ValueError("requires kv_both")
        return self.store

    def register_kv_caches(self, worker, kv_caches):
        self.store.bind(worker, kv_caches)

    def close(self):
        pass


def create_store_adapter(store, extra_config):
    return Adapter(store, extra_config)
