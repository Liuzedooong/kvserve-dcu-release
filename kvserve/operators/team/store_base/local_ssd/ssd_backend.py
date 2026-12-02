"""Local NVMe O_DIRECT object backend for MooncakeStoreConnector experiments.

This intentionally replaces the *payload backend* of the Store adapter: the
vLLM MooncakeStoreConnector still owns prefix-key/hash lifecycle and the
KVServe runtime owns GPU codec/restore. Physical bytes reside in a task-owned
file on /data (node-local NVMe), NOT in a Mooncake host-memory owner and NOT
in a native Mooncake/SPDK SSD replica. Those are different storage systems.

Indexed fixed-size aligned slots, a bounded capacity and unpinned LRU eviction.
No page-cache fallback is allowed: O_DIRECT failure aborts the experiment.
"""
from __future__ import annotations

from collections import OrderedDict
import mmap
import os
from pathlib import Path
import threading
import time

ALIGNMENT = 4096
NOT_FOUND = -704


def align(n: int) -> int:
    if n <= 0:
        raise ValueError("nonpositive SSD payload length")
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


class DirectSSDBackend:
    def __init__(self, mooncake_store, directory, max_bytes):
        self.mooncake_store = mooncake_store
        self.directory = Path(directory).resolve()
        if self.directory == Path('/localssd') or Path('/localssd') not in self.directory.parents:
            raise ValueError("SSD root must be a dedicated directory under /localssd")
        if not self.directory.is_dir():
            raise FileNotFoundError(f"SSD mounted directory missing: {self.directory}")
        self.max_bytes = int(max_bytes)
        if self.max_bytes < ALIGNMENT:
            raise ValueError("SSD capacity too small")
        # O_EXCL prevents accidentally reusing old experiment files/keys.
        self.path = self.directory / 'kv-objects.odirect'
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT, 0o600)
        self.index = OrderedDict()
        self.free_slots = []
        self.next_slot = 0
        self.slot_bytes = None
        self.parent = None
        self.registered = {}
        self.lock = threading.RLock()
        self.stats = dict(read_calls=0, write_calls=0, physical_read_bytes=0,
                          physical_write_bytes=0, read_ns=0, write_ns=0, evictions=0)
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.mooncake_store, name)

    def bind(self, parent):
        self.parent = parent
        parent._event('ssd_backend_ready', device='/data NVMe', direct_io=True,
                      host_mount='/localssd', max_bytes=self.max_bytes,
                      note='separate payload backend, not native Mooncake SPDK replica')

    def register_buffer(self, address, length):
        address, length = int(address), int(length)
        if address <= 0 or length <= 0:
            raise ValueError("invalid registered region")
        self.registered[address] = length
        return 0

    def unregister_buffer(self, address):
        return 0 if self.registered.pop(int(address), None) is not None else NOT_FOUND

    def batch_is_exist(self, keys):
        with self.lock:
            return [int(key in self.index) for key in keys]

    def _slot_for_write(self, key, n):
        unit = align(n)
        if self.slot_bytes is None:
            self.slot_bytes = unit
        if self.slot_bytes != unit:
            raise ValueError("mixed SSD object sizes / profiles in one run")
        if key in self.index:
            return self.index[key][0], False
        if self.free_slots:
            slot = self.free_slots.pop()
        elif (self.next_slot + 1) * unit <= self.max_bytes:
            slot = self.next_slot
            self.next_slot += 1
        else:
            old_key, (slot, _) = self.index.popitem(last=False)
            self.stats['evictions'] += 1
            if self.parent:
                self.parent._event('ssd_lru_evict', key_hash=hash(old_key), slot=slot)
        return slot, True

    def _physical_write(self, slot, data):
        n = len(data)
        unit = align(n)
        start = time.perf_counter_ns()
        with mmap.mmap(-1, unit) as mapping:
            mapping[:n] = data
            if unit > n:
                mapping[n:unit] = bytes(unit - n)
            n_written = os.pwritev(self.fd, [mapping], slot * unit)
            if n_written != unit:
                raise IOError(f"short SSD O_DIRECT write {n_written}/{unit}")
        self.stats['write_calls'] += 1
        self.stats['physical_write_bytes'] += unit
        self.stats['write_ns'] += time.perf_counter_ns() - start

    def _physical_read(self, slot, n):
        unit = align(n)
        start = time.perf_counter_ns()
        with mmap.mmap(-1, unit) as mapping:
            result = os.preadv(self.fd, [mapping], slot * unit)
            if result != unit:
                raise IOError(f"short SSD O_DIRECT read {result}/{unit}")
            data = bytearray(mapping[:n])
        self.stats['read_calls'] += 1
        self.stats['physical_read_bytes'] += unit
        self.stats['read_ns'] += time.perf_counter_ns() - start
        return data

    def _compress_source(self, pointers, lengths):
        import torch
        p = self.parent
        if p is None:
            raise RuntimeError("SSD backend not bound to KV pages")
        if p.mode == 'raw':
            _, value = p._gather_one(pointers, lengths)
            return value
        if len(pointers) != len(lengths) or len(pointers) != 1:
            raise ValueError("expected compressed single contiguous GPU object")
        address = int(pointers[0]); size = int(lengths[0])
        start = address - p.wire_ptr
        if (size != p.payload_bytes or start < 0 or start % p.raw_bytes
                or start + size > p.wire.numel()):
            raise ValueError("compressed wire pointer not from registered GPU staging")
        return p.wire.view(-1)[start:start+size].cpu().numpy().tobytes()

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, replicate_config=None):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError('mismatched SSD PUT metadata')
        if getattr(replicate_config, 'group_ids', None):
            raise ValueError('SSD prototype does not support group-id split')
        with self.lock:
            status = []
            batch_payload_bytes = 0
            for key, pointers, lengths in zip(keys, addrs, sizes):
                if key in self.index:
                    batch_payload_bytes += self.index[key][1]
                    self.index.move_to_end(key)
                    status.append(0)
                    continue
                value = self._compress_source(pointers, lengths)
                slot, is_new = self._slot_for_write(key, len(value))
                if is_new:
                    self._physical_write(slot, value)
                    # A key is only made visible after its payload is complete.
                    self.index[key] = (slot, len(value))
                batch_payload_bytes += len(value)
                status.append(0)
            if keys:
                os.fsync(self.fd)
            if self.parent:
                self.parent._event('ssd_write_batch', keys=len(keys),
                                   bytes=batch_payload_bytes,
                                   physical_written=self.stats['physical_write_bytes'],
                                   resident=len(self.index), evictions=self.stats['evictions'],
                                   direct_io=True)
            return status

    def _restore_destination(self, ptrs, sizes, data):
        import torch
        from gather_scatter import copy_segments
        p = self.parent
        if p.mode == 'raw':
            p._descriptors(p.desc_host_np[0], ptrs, sizes)
            src = torch.frombuffer(data, dtype=torch.uint8)
            with torch.cuda.stream(p.stream):
                p.desc_gpu[0].copy_(p.desc_host[0], non_blocking=True)
                p.scratch.copy_(src, non_blocking=False)
                copy_segments(p.desc_gpu[0], p.scratch, p.num_segments,
                              max(map(int, sizes)), scatter=True)
            p.stream.synchronize()
            return
        if len(ptrs) != 1 or len(sizes) != 1:
            raise ValueError('compressed SSD GET must target one wire buffer')
        target = int(ptrs[0]); size = int(sizes[0])
        if size != p.payload_bytes:
            raise ValueError('SSD format size mismatch')
        payload = torch.frombuffer(data, dtype=torch.uint8)
        if p.host_wire is not None:
            offset = target - int(p.host_wire.data_ptr())
            if not 0 <= offset <= p.host_wire.numel()-size:
                raise ValueError('SSD target outside pinned host wire buffer')
            p.host_wire[offset:offset+size].copy_(payload)
        else:
            offset = target - p.wire_ptr
            if not 0 <= offset <= p.wire.numel()-size:
                raise ValueError('SSD target outside registered GPU wire buffer')
            with torch.cuda.stream(p.stream):
                p.wire.view(-1)[offset:offset+size].copy_(payload.to(p.device))
            p.stream.synchronize()

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, **unused_options):
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError('mismatched SSD GET metadata')
        with self.lock:
            values = []
            for key, pointers, lengths in zip(keys, addrs, sizes):
                entry = self.index.get(key)
                if entry is None:
                    values.append(NOT_FOUND)
                    continue
                slot, size = entry
                data = self._physical_read(slot, size)
                self._restore_destination(pointers, lengths, data)
                self.index.move_to_end(key)
                values.append(size)
            if self.parent:
                self.parent._event('ssd_read_batch', keys=len(keys),
                                   hits=sum(v >= 0 for v in values),
                                   bytes=sum(v for v in values if v > 0),
                                   physical_read=self.stats['physical_read_bytes'],
                                   actual_direct_reads=self.stats['read_calls'],
                                   direct_io=True)
            return values

    def remove(self, key, force=False):
        with self.lock:
            item = self.index.pop(key, None)
            if item is None:
                return NOT_FOUND
            self.free_slots.append(item[0])
            return 0

    def batch_remove(self, keys, force=False):
        return [self.remove(k, force=force) for k in keys]

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.parent:
                self.parent._event('ssd_close', resident=len(self.index),
                                   slot_bytes=self.slot_bytes, **self.stats)
            os.close(self.fd)
            self.mooncake_store.close()
