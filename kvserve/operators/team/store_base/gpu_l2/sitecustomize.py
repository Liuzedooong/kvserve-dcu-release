"""Opt-in vLLM scheduler observations for both experiment arms.

Enable with GPU_L2_SCHED_EVENTS=/absolute/path and put this directory on
PYTHONPATH. The process that imports Scheduler gets a single after-import hook.
"""
import importlib.abc
import importlib.machinery
import functools
import json
import os
import sys
import time


_path = os.environ.get("GPU_L2_SCHED_EVENTS")
_memory_path = os.environ.get("GPU_L2_MEMORY_EVENTS")
_scheduler_target = "vllm.v1.core.sched.scheduler"
_runner_target = "vllm.v1.worker.gpu.model_runner"


def _write(kind, _out_path=None, **fields):
    row = dict(event=kind, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **fields)
    line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    # Containers run as root; host-side analysis must be able to read events.
    fd = os.open(_out_path or _path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def _install(module):
    cls = module.Scheduler
    original_update = cls._update_after_schedule
    original_output = cls.update_from_output
    pending = {}

    @functools.wraps(original_update)
    def update(self, scheduler_output):
        snapshots = []
        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            begin = int(request.num_computed_tokens)
            prompt = int(request.num_prompt_tokens)
            end = begin + int(count)
            snapshots.append(dict(request_id=str(req_id), scheduled_tokens=int(count),
                                  forward_start=begin, forward_end=end,
                                  prompt_tokens=prompt,
                                  forward_prompt_tokens=max(0, min(end, prompt)-min(begin, prompt)),
                                  preemptions=int(request.num_preemptions)))
        result = original_update(self, scheduler_output)
        if snapshots:
            pending[id(scheduler_output)] = snapshots
        return result

    @functools.wraps(original_output)
    def output(self, scheduler_output, model_runner_output):
        # update_from_output receives the completion of this model execution.
        rows = pending.pop(id(scheduler_output), None)
        if rows is None and scheduler_output.num_scheduled_tokens:
            _write("scheduler_observation_missing", request_ids=list(scheduler_output.num_scheduled_tokens))
        for row in rows or ():
            _write("forward_completed", **row)
        return original_output(self, scheduler_output, model_runner_output)

    cls._update_after_schedule = update
    cls.update_from_output = output
    _write("scheduler_hook_installed", scheduler_module=module.__name__)


def _install_memory(module):
    cls = module.GPUModelRunner
    original = cls.initialize_kv_cache

    @functools.wraps(original)
    def initialize_kv_cache(self, kv_cache_config, is_profiling=False,
                            kv_cache_allocation_context=None):
        # Read allocator counters in the owning GPU process. No device memory
        # is allocated by these counters or by the storage-size inspection.
        import torch
        device = self.device

        def sample():
            free, total = torch.cuda.mem_get_info(device)
            return dict(allocated=int(torch.cuda.memory_allocated(device)),
                        reserved=int(torch.cuda.memory_reserved(device)),
                        device_free=int(free), device_total=int(total))

        before = sample()
        result = original(self, kv_cache_config, is_profiling=is_profiling,
                          kv_cache_allocation_context=kv_cache_allocation_context)
        after = sample()
        seen = {}
        incomplete = False
        for tensor in self.kv_caches:
            if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                incomplete = True
                continue
            storage = tensor.untyped_storage()
            seen[int(storage.data_ptr())] = int(storage.nbytes())
        tables = {}
        block_tables = self.block_tables
        known = [table.gpu for table in block_tables.block_tables]
        known.extend(block_tables.input_block_tables)
        for name in ("slot_mappings", "block_table_ptrs", "block_table_strides",
                     "block_sizes_tensor", "kernel_block_sizes_tensor",
                     "slot_mapping_enabled", "input_block_table_ptrs"):
            known.append(getattr(block_tables, name))
        for gpu in known:
            if isinstance(gpu, torch.Tensor) and gpu.is_cuda:
                storage = gpu.untyped_storage()
                tables[int(storage.data_ptr())] = int(storage.nbytes())
        _write("gpu_kv_memory", _out_path=_memory_path, device=str(device),
               runner_class=type(self).__module__ + "." + type(self).__qualname__,
               is_profiling=bool(is_profiling), num_blocks=int(kv_cache_config.num_blocks),
               active_cache_storage_bytes=sum(seen.values()), active_cache_storages=len(seen),
               cache_storage_observation_incomplete=incomplete,
               block_table_slot_mapping_bytes=sum(tables.values()),
               block_table_slot_mapping_storages=len(tables), before=before, after=after,
               note="cache initialization includes connector allocations; metadata is partial")
        return result

    cls.initialize_kv_cache = initialize_kv_cache
    _write("gpu_memory_hook_installed", _out_path=_memory_path, runner_module=module.__name__)


class _Loader(importlib.abc.Loader):
    def __init__(self, original, install):
        self.original = original
        self.install = install

    def create_module(self, spec):
        if hasattr(self.original, "create_module"):
            return self.original.create_module(spec)
        return None

    def exec_module(self, module):
        self.original.exec_module(module)
        self.install(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == _scheduler_target and _path:
            install = _install
        elif fullname == _runner_target and _memory_path:
            install = _install_memory
        else:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot instrument vLLM Scheduler")
        spec.loader = _Loader(spec.loader, install)
        return spec


if _path or _memory_path:
    sys.meta_path.insert(0, _Finder())
