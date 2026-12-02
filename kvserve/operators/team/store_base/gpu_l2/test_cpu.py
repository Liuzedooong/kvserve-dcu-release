"""CPU-only lifecycle and instrumentation checks; no GPU is opened."""
import importlib.util
import functools
import inspect
import json
from collections import OrderedDict
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_scheduler_hook():
    site = load("test_sitecustomize", HERE / "sitecustomize.py")
    request = SimpleNamespace(num_computed_tokens=8, num_prompt_tokens=20,
                              num_preemptions=0)

    class FakeScheduler:
        def __init__(self):
            self.requests = {"r": request}

        def _update_after_schedule(self, scheduler_output):
            for req_id, count in scheduler_output.num_scheduled_tokens.items():
                self.requests[req_id].num_computed_tokens += count

        def update_from_output(self, scheduler_output, model_runner_output):
            return "ok"

    with tempfile.TemporaryDirectory() as directory:
        site._path = str(Path(directory) / "events.jsonl")
        site._install(SimpleNamespace(Scheduler=FakeScheduler, __name__="fake"))
        assert list(inspect.signature(FakeScheduler._update_after_schedule).parameters) == [
            "self", "scheduler_output"]
        assert list(inspect.signature(FakeScheduler.update_from_output).parameters) == [
            "self", "scheduler_output", "model_runner_output"]
        # The platform applies a wraps-based outer patch after our import hook.
        original = FakeScheduler._update_after_schedule
        @functools.wraps(original)
        def platform_wrapper(self, scheduler_output):
            return original(self, scheduler_output)
        FakeScheduler._update_after_schedule = platform_wrapper
        scheduler = FakeScheduler()
        step = SimpleNamespace(num_scheduled_tokens={"r": 15})
        scheduler._update_after_schedule(step)
        assert scheduler.update_from_output(step, object()) == "ok"
        rows = [json.loads(line) for line in Path(site._path).read_text().splitlines()]
        assert [row["event"] for row in rows] == ["scheduler_hook_installed", "forward_completed"]
        row = rows[-1]
        assert (row["forward_start"], row["forward_end"], row["forward_prompt_tokens"]) == (8, 23, 12)


def check_store_lifecycle():
    # Import with stubbed GPU dependencies; no tensor or GPU calls are made.
    sys.modules["torch"] = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda device: None))
    sys.modules["numpy"] = SimpleNamespace()
    sys.modules["gather_scatter"] = SimpleNamespace(copy_segments=lambda *a, **kw: None)
    mod = load("test_gpu_l2_adapter", HERE / "gpu_l2_adapter.py")
    store = object.__new__(mod.GPUResidentStore)
    store._underlying = SimpleNamespace()
    store.lock = threading.RLock()
    store.registered = {}
    store.pool = None
    assert store.register_buffer(1000, 100) == 0
    assert store.register_buffer(1000, 100) == 0
    try:
        store.register_buffer(1000, 101)
        raise AssertionError("conflicting registration accepted")
    except ValueError:
        pass
    store.local = threading.local()
    store.event_log = None
    store.entries = OrderedDict([("a", 0), ("c", 1), ("d", 2)])
    store.free = []
    store.pinned = set()
    store.lease_mode = "serial"
    store.concurrent_no_evict = False
    store.request_leases = mod.RequestLeases()
    store.lease = 0
    store.failed = False
    store.stats = {key: 0 for key in ("lookup_calls", "lookup_keys", "lookup_hits",
        "lookup_misses", "evicted", "get_calls", "get_keys", "get_hits", "get_misses",
        "get_restored_bytes", "get_payload_bytes")}
    store._event = lambda *a, **k: None
    store.block_tokens = 16
    def original_lookup(num_tokens, keys):
        results = store.batch_is_exist(keys)
        count = 0
        for value in results:
            if not value:
                break
            count += 1
        return SimpleNamespace(hit_length=count * 16)
    store.worker = SimpleNamespace(lookup=original_lookup)
    store._install_lookup_hook()
    assert store.worker.lookup(64, ["a", "b", "c", "d"]).hit_length == 16
    assert store.pinned == {"a"}  # Hits after the hole are not pinned.
    assert store._reserve() == 1
    assert store._reserve() == 2
    assert store._reserve() is None
    assert store.remove("a") == mod.NO_CAPACITY

    class FakeDecision:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return self.answer, False
        def build_connector_meta(self, scheduler_output):
            return scheduler_output
        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            return None
    original_import = mod.importlib.import_module
    mod.importlib.import_module = lambda name: SimpleNamespace(MooncakeStoreScheduler=FakeDecision)
    try:
        store._install_scheduler_decision_hook()
    finally:
        mod.importlib.import_module = original_import
    decision = FakeDecision()
    decision.answer = 0
    assert decision.get_num_new_matched_tokens(SimpleNamespace(request_id="req"), 16) == (0, False)
    assert not store.pinned  # L1 covers external prefix; no GET occurs.
    assert store._reserve() == 0
    store.pool, store.device, store.raw_bytes, store.slot_bytes = object(), "fake", 256, 68
    store.batch_size, store.block_tokens = 32, 16
    store.restore_backend, store.paged_restore = "original", None
    assert store.batch_get_into_multi_buffers(["absent"], [[123]], [[256]]) == [mod.NOT_FOUND]
    assert store.stats["get_misses"] == 1
    store.num_segments, store.regions = 2, [(1000, 1100), (2000, 2200)]
    store.raw_bytes = 100
    store.page_templates, store.num_blocks = [(1000, 40), (2000, 60)], 2
    store._validate_vectors([1000, 2000], [40, 60])
    store._validate_vectors([1040, 2060], [40, 60])
    try:
        store._validate_vectors([1040, 2000], [40, 60])
        raise AssertionError("out-of-region pointer accepted")
    except ValueError:
        pass
    store.regions, store.page_templates = [(1000, 1200)], [(1000, 40), (1020, 60)]
    try:
        store._validate_vectors([1000, 1020], [40, 60])
        raise AssertionError("overlapping segments accepted")
    except ValueError:
        pass


def check_memory_hook():
    site = load("test_memory_sitecustomize", HERE / "sitecustomize.py")
    class FakeStorage:
        def __init__(self, ptr, size): self.ptr, self.size = ptr, size
        def data_ptr(self): return self.ptr
        def nbytes(self): return self.size
    class FakeTensor:
        def __init__(self, ptr, size): self.storage = FakeStorage(ptr, size); self.is_cuda = True
        def untyped_storage(self): return self.storage
    class FakeCuda:
        @staticmethod
        def mem_get_info(device): return (900, 2000)
        @staticmethod
        def memory_allocated(device): return 100
        @staticmethod
        def memory_reserved(device): return 150
    sys.modules["torch"] = SimpleNamespace(Tensor=FakeTensor, cuda=FakeCuda)
    class FakeRunner:
        def __init__(self): self.device = "fake"
        def initialize_kv_cache(self, kv_cache_config, is_profiling=False, kv_cache_allocation_context=None):
            self.kv_caches = [FakeTensor(10, 512), FakeTensor(10, 512)]
            self.block_tables = SimpleNamespace(block_tables=[SimpleNamespace(gpu=FakeTensor(20, 8))],
                input_block_tables=[FakeTensor(30, 8)])
            for idx, name in enumerate(("slot_mappings", "block_table_ptrs", "block_table_strides",
                     "block_sizes_tensor", "kernel_block_sizes_tensor", "slot_mapping_enabled",
                     "input_block_table_ptrs")):
                setattr(self.block_tables, name, FakeTensor(40 + idx, 4))
    with tempfile.TemporaryDirectory() as directory:
        site._memory_path = str(Path(directory) / "memory.jsonl")
        site._install_memory(SimpleNamespace(GPUModelRunner=FakeRunner, __name__="fake_v2"))
        FakeRunner().initialize_kv_cache(SimpleNamespace(num_blocks=8))
        rows = [json.loads(line) for line in Path(site._memory_path).read_text().splitlines()]
        assert rows[-1]["active_cache_storage_bytes"] == 512
        assert rows[-1]["block_table_slot_mapping_bytes"] == 44
        assert rows[-1]["runner_class"].endswith("FakeRunner")


def check_event_join():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        replay = root / "replay"
        replay.mkdir()
        (replay / "summary.json").write_text('{"status":"complete"}')
        req = {"request_id": "req1", "phase": "measured", "input_tokens": 20,
               "historical_prefix_tokens": 10, "actual_cached_tokens": 8,
               "first_token_ttft_s": 0.2, "e2e_s": 1.2,
               "events": [{"data": {"id": "cmpl-req1"}}]}
        (replay / "requests.jsonl").write_text(json.dumps(req) + "\n")
        sched = [{"event": "scheduler_hook_installed"},
                 {"event": "forward_completed", "request_id": "cmpl-req1-0-abcdef12",
                  "prompt_tokens": 20, "forward_start": 8, "forward_end": 20,
                  "forward_prompt_tokens": 12}]
        (root / "scheduler").write_text("\n".join(json.dumps(x) for x in sched))
        result = root / "joined.json"
        env = dict(os.environ)
        env.pop("GPU_L2_SCHED_EVENTS", None)
        subprocess.run([sys.executable, str(HERE / "analyze_events.py"), str(replay),
                        "--scheduler", str(root / "scheduler"), "--out", str(result)],
                       check=True, capture_output=True, env=env)
        joined = json.loads(result.read_text())["requests"][0]
        assert joined["forward_prompt_tokens"] == 12
        assert joined["historical_prefix_forward_tokens"] == 2
        engine_id = "cmpl-req1-0-abcdef12"
        l2 = [{"event": "bound", "pid": 7},
              {"event": "codec_self_check", "codes_ok": True, "scale_ok": True, "decode_ok": True},
              {"event": "scatter_self_check", "target_readback_ok": True,
               "tensor_kv_sentinels_ok": True, "neighbors_unchanged": True, "target_restored": True},
              {"event": "scheduler_decision", "request_id": engine_id, "pid": 7},
              {"event": "load_begin", "request_id": engine_id, "pid": 7,
               "load_id": 1, "vllm_cached_tokens": 8},
              {"event": "get", "request_id": engine_id, "pid": 7, "load_id": 1,
               "hits": 1, "misses": 0, "restored_tokens": 16},
              {"event": "load_end", "request_id": engine_id, "pid": 7, "load_id": 1,
               "get_calls": 1, "get_hits": 1, "get_misses": 0, "error": None}]
        (root / "l2").write_text("\n".join(json.dumps(x) for x in l2))
        l2_result = root / "joined_l2.json"
        command = [sys.executable, str(HERE / "analyze_events.py"), str(replay),
                   "--scheduler", str(root / "scheduler"), "--l2", str(root / "l2")]
        subprocess.run(command + ["--out", str(l2_result)], check=True, capture_output=True, env=env)
        assert json.loads(l2_result.read_text())["measured_l2_restored_tokens"] == 16
        (root / "l2").write_text("\n".join(json.dumps(x) for x in l2 + [{"event": "fatal_gpu_error"}]))
        assert subprocess.run(command + ["--out", str(root / "bad.json")],
                              capture_output=True, env=env).returncode != 0


def check_pairing():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = []
        for mode in ("raw", "compressed"):
            arm = root / mode
            arm.mkdir()
            config = dict(mode=mode, trace_sha256="trace", request_ids=["r"], model="qwen",
                          physical_kv_bytes_declared=100, schedule="serial", gap_scale=0,
                          salt="session", seed=1, sampling={})
            (arm / "config.json").write_text(json.dumps(config))
            (arm / "summary.json").write_text('{"status":"complete"}')
            request = dict(request_id="r", phase="measured", prompt_sha256="p", max_tokens=1,
                           send_monotonic_ns=0, end_monotonic_ns=1000000000, input_tokens=10,
                           first_token_ttft_s=.1, e2e_s=1., actual_cached_tokens=5, output_token_ids=[8])
            (arm / "requests.jsonl").write_text(json.dumps(request) + "\n")
            events = {"requests": [dict(request_id="r", forward_prompt_tokens=5,
                        historical_prefix_forward_tokens=2, l2_restored_tokens=3 if mode == "compressed" else 0)]}
            event_path = root / (mode + "-events")
            event_path.write_text(json.dumps(events))
            paths.append((arm, event_path))
        result = root / "paired.json"
        subprocess.run([sys.executable, str(HERE / "compare_events.py"), str(paths[0][0]), str(paths[1][0]),
                        "--raw-events", str(paths[0][1]), "--compressed-events", str(paths[1][1]),
                        "--out", str(result)], check=True, capture_output=True)
        paired = json.loads(result.read_text())
        assert paired["compressed"]["l2_restored_tokens"] == 3
        assert paired["first_token_equal"] == 1 and paired["all_output_tokens_equal"] == 1


if __name__ == "__main__":
    check_scheduler_hook()
    check_memory_hook()
    check_store_lifecycle()
    check_event_join()
    check_pairing()
    print("CPU lifecycle and scheduler-hook checks passed; GPU execution not tested")
