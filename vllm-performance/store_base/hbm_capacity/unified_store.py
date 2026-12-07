"""Single logical HBM KV-residency experiment with a strict byte budget.

Unlike the legacy GPU-L2 prototype, this Store adapter is the *only* external
cached-KV namespace. The vLLM BF16 pages are the active model workspace; all
other resident KV pages are stored in its same-budget compressed HBM index.
There is no CPU/SSD tier, no additional GPU L2 cache, and no reject-on-full
policy. Unleased resident objects are evicted by genuine recency-order LRU.

The compression layer is the same configurable KVServe DCU runtime used by
P/D and the SSD Store scenario. It owns only encoding/decoding and GPU events.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import logging
import os
import threading
import time

import torch

from leases import RequestLeases
from hooks import HBMRequestHooks
from kvserve_v1.compression.runtime.dcu import resolve_profile, create_paged_runtime

NOT_FOUND = -704
PINNED = -200
LOG = logging.getLogger(__name__)


def event(path, kind, **fields):
    row = dict(event=kind, monotonic_ns=time.monotonic_ns(), wall_ns=time.time_ns(),
               pid=os.getpid(), **fields)
    line = json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n'
    if path:
        with open(path, 'a') as f:
            f.write(line)
    LOG.warning('HBM_CACHE %s', line.rstrip())


class UnifiedHBMStore(HBMRequestHooks):
    def __init__(self, underlying, config):
        if any(k in config for k in ('concurrent_no_evict', 'no_evict', 'l2_budget_bytes')):
            raise ValueError('This scenario has only a single HBM budget and LRU; no L2/reject policy')
        self._underlying = underlying
        self.total_budget = int(config['total_hbm_budget_bytes'])
        self.metadata_reserve = int(config.get('metadata_reserve_bytes', 64<<20))
        self.batch_size = int(config.get('descriptor_batch_size', 8))
        self.operator_profile = resolve_profile(config.get('operator_profile', 'int4-g128'))
        # Logging every LRU victim causes file-system interference at high
        # concurrency. Keep inexpensive aggregate stats unless explicitly asked.
        self.trace_evictions = bool(config.get('trace_evictions', False))
        if not 1 <= self.batch_size <= 16 or self.total_budget <= self.metadata_reserve:
            raise ValueError('Invalid HBM budget / batch size')
        self.lease_mode = 'request'
        self.lock = threading.RLock()
        self.local = threading.local()
        self.request_leases = RequestLeases()
        self.pinned = set()
        self.entries = OrderedDict()
        self.free = []
        self.registered = {}
        self.regions = []
        self.event_log = config.get('event_log')
        self.stats = dict(lookup_calls=0, lookup_keys=0, lookup_hits=0,
                          lookup_misses=0, put_calls=0, put_keys=0,
                          put_inserted=0, put_existing=0, put_rejected=0,
                          evicted=0, get_calls=0, get_keys=0, get_hits=0,
                          get_misses=0, get_restored_bytes=0,
                          get_payload_bytes=0)
        self.closed = False
        self.failed = False
        self.lease = 0
        self.next_load_id = 0
        self.worker = self.device = None
        self.stream = self.wire = self.pool = self.runtime = None

    def __getattr__(self, name):
        return getattr(self._underlying, name)

    def _event(self, kind, **fields):
        event(self.event_log, kind, backend='single_budget_hbm',
              profile=self.operator_profile.name,
              request_id=getattr(self.local, 'request_id', None),
              load_id=getattr(self.local, 'load_id', None), **fields)

    def register_buffer(self, address, length):
        address, length = int(address), int(length)
        if address <= 0 or length <= 0:
            raise ValueError('invalid KV GPU registration')
        with self.lock:
            if address in self.registered and self.registered[address] != length:
                raise ValueError('conflicting GPU registrations')
            self.registered[address] = length
        return 0

    def unregister_buffer(self, address):
        with self.lock:
            if self.registered.pop(int(address), None) is None:
                return NOT_FOUND
            if self.runtime is not None:
                # Safe failure: do not reuse memory after the model releases KV.
                self.failed = True
            return 0

    def bind(self, worker, kv_caches):
        if worker.tp_size != 1 or len(worker.token_dbs) != 1:
            raise ValueError('HBM capacity study requires TP1 and one KV group')
        group = worker._kv_cache_groups[0]
        if type(group.kv_cache_spec).__name__ != 'FullAttentionSpec':
            raise ValueError('HBM capacity study supports FullAttentionSpec only')
        db = worker.token_dbs[0]
        if (type(db.store_layout).__name__ != 'RankLocalStoreLayout'
                or db.block_size != db.hash_block_size
                or len(db.store_layout.local_shard_ids) != 1):
            raise ValueError('Expected rank-local full-block Store geometry')
        cache_layout = worker.cache_config.get_resolved_kv_cache_layout()
        if not cache_layout.is_layer_compact or not cache_layout.is_block_compact:
            raise ValueError('HBM KV must be layer/block compact')
        tensors = list(kv_caches.values())
        if len(tensors) != 36 or any(t.device.type != 'cuda' or t.dtype != torch.bfloat16
                                     for t in tensors):
            raise ValueError('Expected 36 HCU BF16 KV tensors')
        if len({t.device for t in tensors}) != 1:
            raise ValueError('Expected exactly one HBM device')
        self.worker = worker
        self.device = tensors[0].device
        self.num_blocks = worker.num_blocks
        self.block_tokens = db.block_size
        torch.cuda.set_device(self.device)
        storages = {}
        pages = {}
        base_to_tensor = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            region_base, region_length = int(storage.data_ptr()), int(storage.nbytes())
            if tensor.shape[0] != self.num_blocks or tensor.ndim != 5:
                raise ValueError('KV layout must be block-addressable')
            storages[region_base] = region_length
            expected = 1
            for stride, extent in sorted((int(s), int(n)) for s, n in
                                         zip(tensor.stride()[1:], tensor.shape[1:]) if n > 1):
                if stride != expected:
                    raise ValueError('KV page has non-dense storage')
                expected *= extent
            length = expected * tensor.element_size()
            base = int(tensor.data_ptr())
            if int(tensor.stride(0)) * tensor.element_size() != length:
                raise ValueError('Non-block-compact KV page')
            pages[base] = length
            base_to_tensor[base] = tensor
        if self.registered != storages:
            raise ValueError('Model KV registration mismatch')
        self.regions = [(base, base+size) for base, size in storages.items()]
        addresses, sizes = db.prepare_value_for_block(0)
        self.page_templates = [(int(a), int(n)) for a,n in zip(addresses, sizes)]
        if set(self.page_templates) != set(pages.items()):
            raise ValueError('Store logical descriptors mismatch physical KV pages')
        self.tensor_pages = [base_to_tensor[base] for base,_ in self.page_templates]
        self.num_segments = len(self.page_templates)
        self.raw_bytes = sum(size for _,size in self.page_templates)
        if self.raw_bytes != 36 * 256 * 1024 or self.num_blocks <= 2:
            raise ValueError('Unsupported Qwen3-8B cache geometry')
        for block in (0,1,self.num_blocks-1):
            a,n = db.prepare_value_for_block(block)
            assert self._validate_vectors(a,n) == block
        active_bytes = sum(storages.values())
        if active_bytes >= self.total_budget:
            raise ValueError('Active BF16 KV alone exceeds HBM budget')
        before = torch.cuda.memory_allocated(self.device)
        self.stream = torch.cuda.Stream(device=self.device)
        # Runtime owns the codec arena; this is the single staging/workspace
        # within the fixed budget, not another resident cache tier.
        self.wire = torch.empty((self.batch_size, self.raw_bytes),
                                dtype=torch.uint8, device=self.device)
        self.runtime = create_paged_runtime(
            self.operator_profile, self.tensor_pages, self.wire, self.stream,
            self.batch_size, encode=True, native=False
        )
        self.slot_bytes = self.runtime.payload_bytes
        temporary = torch.cuda.memory_allocated(self.device) - before
        available = self.total_budget - active_bytes - temporary - self.metadata_reserve
        slots = available // self.slot_bytes
        if slots < self.batch_size:
            raise ValueError(f'HBM budget insufficient for concurrent LRU: total={self.total_budget} '
                             f'active={active_bytes} temporary={temporary} compressed_slots={slots}')
        self.pool = torch.empty((slots, self.slot_bytes), dtype=torch.uint8, device=self.device)
        with torch.cuda.stream(self.stream):
            self.pool.zero_()
            self.wire.zero_()
        self.stream.synchronize()
        self.free = list(reversed(range(slots)))
        self._install_lookup_hook()
        self._install_scheduler_decision_hook()
        self._install_request_hooks()
        self._event('bound', budget_bytes=self.total_budget, active_bf16_storage_bytes=active_bytes,
                    runtime_workspace_bytes=temporary, metadata_reserve_bytes=self.metadata_reserve,
                    pool_bytes=slots*self.slot_bytes, charged_bytes=active_bytes+temporary+self.metadata_reserve+slots*self.slot_bytes,
                    spare_bytes=self.total_budget-active_bytes-temporary-self.metadata_reserve-slots*self.slot_bytes,
                    slots=slots, slot_bytes=self.slot_bytes, block_tokens=self.block_tokens,
                    no_l2=True, eviction_policy='LRU', put_reject_policy=False)

    def batch_is_exist(self, keys):
        with self.lock:
            hits = [int(not self.failed and key in self.entries) for key in keys]
            if getattr(self.local, 'in_lookup', False):
                if self.local.lookup_candidates is not None:
                    raise ValueError('Multiple existence queries in one lookup')
                self.local.lookup_candidates = list(keys)
                self.local.lookup_results = list(hits)
            return hits

    def _reserve(self):
        if self.free:
            return self.free.pop()
        for key,slot in self.entries.items():
            if key not in self.pinned and not self.request_leases.pinned(key):
                # Returning immediately avoids iterating over the mutated dict.
                del self.entries[key]
                self.stats['evicted'] += 1
                if self.trace_evictions:
                    self._event('lru_evict', resident=len(self.entries), slot=slot,
                                evicted_total=self.stats['evicted'])
                return slot
        # Never evict a lease-protected page or pretend a rejected PUT succeeded.
        raise RuntimeError('No evictable HBM KV: all slots are leased; experiment invalid')

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, replicate_config=None):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError('Mismatched HBM PUT arrays')
        if getattr(replicate_config, 'group_ids', None):
            raise ValueError('Group split not supported by HBM example')
        with self.lock:
            if self.failed or self.runtime is None:
                raise RuntimeError('HBM runtime not available')
            torch.cuda.set_device(self.device)
            self.stats['put_calls'] += 1
            self.stats['put_keys'] += len(keys)
            started = time.perf_counter_ns()
            inserted = 0
            for key, ptrs, lens in zip(keys, addrs, sizes):
                if key in self.entries:
                    self.entries.move_to_end(key)
                    self.stats['put_existing'] += 1
                    continue
                block = self._validate_vectors(ptrs, lens)
                # Codec and KV storage views are shared with P/D and SSD.
                encoded = self.runtime.encode([block])
                encoded.event.synchronize()
                slot = self._reserve()
                with torch.cuda.stream(self.stream):
                    self.pool[slot].copy_(self.wire[0,:self.slot_bytes], non_blocking=True)
                self.stream.synchronize()
                self.entries[key] = slot
                inserted += 1
            self.stats['put_inserted'] += inserted
            self._event('put', keys=len(keys), ok=len(keys), inserted=inserted, rejected=0,
                        resident=len(self.entries), evicted_total=self.stats['evicted'],
                        elapsed_ms=(time.perf_counter_ns()-started)/1e6)
            return [0]*len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError('Mismatched HBM GET arrays')
        with self.lock:
            if self.failed or self.runtime is None:
                return [NOT_FOUND]*len(keys)
            torch.cuda.set_device(self.device)
            self.stats['get_calls'] += 1
            self.stats['get_keys'] += len(keys)
            started = time.perf_counter_ns()
            results=[]
            hits=0
            for base in range(0,len(keys),self.batch_size):
                pending=[]
                for idx in range(base,min(base+self.batch_size,len(keys))):
                    key = keys[idx]
                    slot = self.entries.get(key)
                    if slot is None:
                        self.stats['get_misses'] += 1
                        results.append(NOT_FOUND)
                        continue
                    block = self._validate_vectors(addrs[idx], sizes[idx])
                    staging_slot = len(pending)
                    pending.append((staging_slot, block, slot))
                    self.entries.move_to_end(key)
                    results.append(self.raw_bytes)
                    hits += 1
                if pending:
                    with torch.cuda.stream(self.stream):
                        for staging_slot, block, slot in pending:
                            self.wire[staging_slot,:self.slot_bytes].copy_(self.pool[slot],non_blocking=True)
                    self.runtime.decode([(i,b) for i,b,_ in pending]).synchronize()
            self.stats['get_hits'] += hits
            self.stats['get_restored_bytes'] += hits*self.raw_bytes
            self.stats['get_payload_bytes'] += hits*self.slot_bytes
            if getattr(self.local,'load_id',None) is not None:
                self.local.load_get_calls += 1
                self.local.load_get_hits += hits
                self.local.load_get_misses += len(keys)-hits
            self._event('get', keys=len(keys), hits=hits, misses=len(keys)-hits,
                        restored_tokens=hits*self.block_tokens,
                        restored_bytes=hits*self.raw_bytes, payload_bytes=hits*self.slot_bytes,
                        elapsed_ms=(time.perf_counter_ns()-started)/1e6,
                        resident=len(self.entries), evicted_total=self.stats['evicted'])
            return results

    def remove(self, key, force=False):
        with self.lock:
            if not force and self.request_leases.pinned(key):
                return PINNED
            slot = self.entries.pop(key,None)
            if slot is None:
                return NOT_FOUND
            self.free.append(slot)
            return 0

    def batch_remove(self, keys, force=False):
        return [self.remove(k, force=force) for k in keys]

    def remove_all(self, force=False):
        with self.lock:
            if not force and self.request_leases.references:
                return PINNED
            self.entries.clear()
            self.request_leases.clear()
            self.free = list(reversed(range(self.pool.shape[0]))) if self.pool is not None else []
            return 0

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed=True
            if self.runtime is not None:
                self.runtime.close()
            self._event('close', **self.stats, resident=len(self.entries),
                        active_request_leases=len(self.request_leases.requests),
                        pinned_keys=len(self.request_leases.references))
            self.entries.clear()
            self.registered.clear()
            self.request_leases.clear()
            self.pool=self.wire=self.runtime=self.stream=None
            self._underlying.close()


class Adapter:
    def __init__(self, store, extra_config):
        config = extra_config.get('hbm_cache')
        if not isinstance(config, dict):
            raise ValueError('hbm_cache config is required')
        if extra_config.get('lookup_async', False):
            raise ValueError('HBM LRU needs synchronous lookup for page leases')
        self.store = UnifiedHBMStore(store, config)

    def initialize_worker(self, worker):
        if worker._capacity_only:
            raise ValueError('HBM study requires kv_both')
        return self.store

    def register_kv_caches(self, worker, kv_caches):
        self.store.bind(worker, kv_caches)

    def close(self):
        pass


def create_store_adapter(store, extra_config):
    return Adapter(store, extra_config)
