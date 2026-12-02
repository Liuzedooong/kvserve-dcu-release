"""Regression checks for overlapping request leases and release paths."""
from leases import RequestLeases
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import sys

sys.modules["torch"] = SimpleNamespace()
sys.modules["numpy"] = SimpleNamespace()
sys.modules["gather_scatter"] = SimpleNamespace(copy_segments=lambda *args, **kwargs: None)
import gpu_l2_adapter as module


def test_overlapping_leases():
    leases = RequestLeases()
    leases.replace("a", ["shared", "a-only", "shared"])
    leases.replace("b", ["shared", "b-only"])
    assert leases.references["shared"] == 2
    assert leases.release("a") == 2
    assert leases.pinned("shared") and leases.pinned("b-only")
    assert not leases.pinned("a-only")
    leases.replace("b", ["replacement"])
    assert not leases.pinned("shared") and leases.pinned("replacement")
    assert leases.release("b") == 1
    assert leases.release("b") == 0
    assert not leases.references


def test_scheduler_lifecycle():
    store = object.__new__(module.GPUResidentStore)
    store._underlying = SimpleNamespace()
    store.lock = threading.RLock()
    store.local = threading.local()
    store.lease_mode = "request"
    store.concurrent_no_evict = False
    store.request_leases = RequestLeases()
    store.pinned = set()
    store.lease = 0
    store.failed = False
    store.block_tokens = 16
    store.entries = OrderedDict([("shared", 0), ("a", 1), ("b", 2)])
    store.free = []
    store.stats = {key: 0 for key in ("lookup_calls", "lookup_keys", "lookup_hits",
                                      "lookup_misses", "evicted")}
    store._event = lambda *args, **kwargs: None
    def lookup(tokens, keys):
        hits = store.batch_is_exist(keys)
        return SimpleNamespace(hit_length=sum(hits) * 16)
    store.worker = SimpleNamespace(lookup=lookup)
    store._install_lookup_hook()
    class Scheduler:
        def get_num_new_matched_tokens(self, request, computed):
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(store.worker.lookup_for_request, 32, request.keys,
                                     request.request_id).result()
            return (result.hit_length if computed == 0 else 0), False
        def build_connector_meta(self, output):
            return output
        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            return None
    original_import = module.importlib.import_module
    module.importlib.import_module = lambda name: SimpleNamespace(MooncakeStoreScheduler=Scheduler)
    try:
        store._install_scheduler_decision_hook()
    finally:
        module.importlib.import_module = original_import
    scheduler = Scheduler()
    a = SimpleNamespace(request_id="a", keys=["shared", "a"])
    b = SimpleNamespace(request_id="b", keys=["shared", "b"])
    scheduler.get_num_new_matched_tokens(a, 0)
    scheduler.get_num_new_matched_tokens(b, 0)
    assert store._reserve() is None
    scheduler.build_connector_meta(SimpleNamespace(finished_req_ids={"a"}, preempted_req_ids=set()))
    assert store.request_leases.pinned("shared")
    assert not store.request_leases.pinned("a")
    assert store._reserve() == 1
    scheduler.get_num_new_matched_tokens(b, 32)
    assert not store.request_leases.references
    assert store._reserve() == 0
    b.keys = ["b"]
    scheduler.get_num_new_matched_tokens(b, 0)
    scheduler.update_state_after_alloc(b, None, 0)
    assert not store.request_leases.references
    scheduler.get_num_new_matched_tokens(b, 0)
    scheduler.build_connector_meta(SimpleNamespace(finished_req_ids=set(), preempted_req_ids={"b"}))
    assert not store.request_leases.references

    class BadKeys:
        request_id = "broken"
        @property
        def keys(self):
            raise RuntimeError("lookup failed")
    try:
        scheduler.get_num_new_matched_tokens(BadKeys(), 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("lookup failure was swallowed")
    assert not store.request_leases.references


if __name__ == "__main__":
    test_overlapping_leases()
    test_scheduler_lifecycle()
    print("request lease reference counts passed")
