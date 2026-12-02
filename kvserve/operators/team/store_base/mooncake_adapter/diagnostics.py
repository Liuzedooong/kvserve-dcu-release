"""Optional tracing and byte-level diagnostics for the Store adapter."""
import functools
import hashlib
import importlib
import time

import torch

from gather_scatter import copy_segments


class StoreDiagnostics:
    def _install_hooks(self):
        module = importlib.import_module(type(self.worker).__module__)
        store = self
        for name in ("KVCacheStoreSendingThread", "KVCacheStoreRecvingThread"):
            cls = getattr(module, name)
            original = cls._handle_request
            if getattr(original, "_mooncake_int4_hook", False):
                raise RuntimeError("request hook already installed")

            @functools.wraps(original)
            def handle(thread, req_meta, _original=original, _name=name):
                store.local.request_id = str(req_meta.req_id)
                load = _name.endswith("RecvingThread")
                if load:
                    with store.lock:
                        store.load_id += 1
                        store.local.load_id = store.load_id
                    store.local.get_calls = store.local.get_misses = 0
                    spec = getattr(req_meta, "load_spec", None)
                    store._event("load_begin", token_len=getattr(spec, "token_len", None),
                                 vllm_cached_tokens=getattr(spec, "vllm_cached_tokens", None))
                error = None
                try:
                    return _original(thread, req_meta)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    if load:
                        store._event("load_end", error=error, get_calls=store.local.get_calls,
                                     get_misses=store.local.get_misses)
                        store.local.load_id = None
                    store.local.request_id = None
            handle._mooncake_int4_hook = True
            cls._handle_request = handle

    def _gather_one(self, addresses, sizes):
        block = self._validate_vectors(addresses, sizes)
        self._descriptors(self.desc_host_np[0], addresses, sizes)
        with torch.cuda.stream(self.stream):
            self.desc_gpu[0].copy_(self.desc_host[0], non_blocking=True)
            copy_segments(self.desc_gpu[0], self.scratch, self.num_segments, max(map(int, sizes)), scatter=False)
        self.stream.synchronize()
        return block, self.scratch.cpu().numpy().tobytes()

    def _target_matches(self, block_id, reference):
        offset = 0
        for tensor, (_, size) in zip(self.tensor_pages, self.page_templates):
            # Compare full logical tensor bytes through the original KV view,
            # independently of the gather kernel's inverse mapping.
            part = bytearray(reference[offset:offset+size])
            expected = torch.frombuffer(part, dtype=torch.bfloat16).as_strided(
                tuple(tensor.shape[1:]), tuple(tensor.stride()[1:]))
            got = tensor[block_id].cpu().contiguous().view(torch.uint8)
            if not torch.equal(got, expected.contiguous().view(torch.uint8)):
                return False
            offset += size
        return offset == len(reference)

    def _verify_store_payload(self, key, slot, original_payload):
        # Force a real Mooncake GET into a poisoned registered GPU buffer.
        self.wire[slot, :self.payload_bytes].fill_(0xa5)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter_ns()
        values = list(self._underlying.batch_get_into_multi_buffers(
            [key], [[self.wire_ptr + slot*self.raw_bytes]], [[self.payload_bytes]]))
        torch.cuda.synchronize(self.device)
        actual = self.wire[slot, :self.payload_bytes].cpu().numpy().tobytes()
        ok = values == [self.payload_bytes] and actual == original_payload
        self._event("diagnostic_store_roundtrip", status=values, expected_bytes=self.payload_bytes,
                    exact_payload_bytes_equal=ok, payload_sha256=hashlib.sha256(actual).hexdigest(),
                    elapsed_ms=(time.perf_counter_ns()-start)/1e6)
        if not ok:
            raise RuntimeError("actual Mooncake payload GET differs from PUT bytes")

    def _verify_provider(self, key):
        if self.route_verified or not self.expected_endpoint:
            return
        replicas = self._underlying.batch_get_replica_desc([key]).get(key, [])
        endpoints = []
        for replica in replicas:
            if not replica.is_memory_replica():
                continue
            buffer = getattr(replica.get_memory_descriptor(), "buffer_descriptor", None)
            endpoint = getattr(buffer, "transport_endpoint_", None)
            if endpoint is None:
                endpoint = getattr(buffer, "transport_endpoint", None)
            endpoints.append(endpoint() if callable(endpoint) else endpoint)
        route_ok = len(replicas) == 1 and endpoints == [self.expected_endpoint]
        self._event("provider_route", verified=route_ok,
                    expected_endpoint=self.expected_endpoint, actual_endpoints=endpoints)
        if not route_ok:
            raise RuntimeError("Mooncake object did not use expected memory segment")
        self.route_verified = True

