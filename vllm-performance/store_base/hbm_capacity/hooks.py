"""Scheduler/request lease methods adapted from tested HCU Store integration.

These hooks preserve in-flight page references while an HBM LRU entry is used.
No historical L2/no-evict implementation is imported at runtime.
"""
import functools
import importlib
import threading
import types


class HBMRequestHooks:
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
                                raise RuntimeError("single-budget HBM cache lookup requires a scheduler request ID")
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

            if getattr(original, "_hbm_capacity_hook", False):
                raise RuntimeError("single-budget HBM cache scheduler decision hook already installed")
            decide._hbm_capacity_hook = True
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
                if getattr(original, "_hbm_capacity_hook", False):
                    raise RuntimeError("single-budget HBM cache transfer hook already installed")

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

                handler._hbm_capacity_hook = True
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
