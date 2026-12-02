"""CPU reference and adapter status checks; never accesses GPU or Store."""
import importlib.util
import json
import subprocess
import tempfile
import threading
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpu_reference import _fp32_to_bf16_bits, verify_int4, verify_raw


def check_reference():
    values = np.array([((i * 37) % 113 - 56) / 8 for i in range(128)], dtype=np.float32)
    raw = _fp32_to_bf16_bits(values).tobytes()
    q = np.where(values < 0, -np.floor(-values + .5), np.floor(values + .5)).astype(np.int16)
    codes = ((q[::2]+8) | ((q[1::2]+8) << 4)).astype(np.uint8).tobytes()
    payload = codes + np.array([1.0], dtype="<f4").tobytes()
    decoded = _fp32_to_bf16_bits(q.astype(np.float32)).tobytes()
    report, reference = verify_int4(raw, payload, decoded)
    assert report["all_restored_bytes_match_cpu"] and reference == decoded
    # A one-level alternate rounding at an exact half-step is reported while
    # the actual wire decode remains bit-exact and within the error bound.
    index = int(np.where(values == np.float32(.5))[0][0])
    q2 = q.copy(); q2[index] = 0
    codes2 = ((q2[::2]+8) | ((q2[1::2]+8) << 4)).astype(np.uint8).tobytes()
    decoded2 = _fp32_to_bf16_bits(q2.astype(np.float32)).tobytes()
    alternate, _ = verify_int4(raw, codes2 + np.array([1.0], dtype="<f4").tobytes(), decoded2)
    assert alternate["code_values_differing_from_cpu"] == 1
    assert alternate["max_quant_level_difference"] == 1 and alternate["error_bound_violations"] == 0
    assert verify_raw(raw, raw, raw)[0]["all_raw_bytes_equal"]
    for broken in (bytes([payload[0] ^ 1]) + payload[1:], payload[:-1]):
        try:
            verify_int4(raw, broken, decoded)
            raise AssertionError("corrupt payload accepted")
        except ValueError:
            pass


def check_factory_namespace():
    # Import with stubbed GPU modules, without opening hardware.
    sys.modules["torch"] = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda _: None,
                                                                 synchronize=lambda _: None))
    sys.modules["gather_scatter"] = SimpleNamespace(copy_segments=lambda *a, **k: None)
    fake_base = type("Base", (), {"_validate_vectors": lambda *a: None,
                                   "_descriptors": lambda *a: None})
    sys.modules["gpu_l2_adapter"] = SimpleNamespace(GPUResidentStore=fake_base, event=lambda *a, **k: None)
    spec = importlib.util.spec_from_file_location("fake_store_adapter", HERE / "store_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    page = 256 * 1024
    pages = [(4 + index * page, page) for index in range(36)]
    assert mod._fused_geometry_supported(pages, 36 * page)
    assert not mod._fused_geometry_supported(pages[:-1], 36 * page)
    assert not mod._fused_geometry_supported([(5, page)] + pages[1:], 36 * page)
    assert not mod._fused_geometry_supported([(4, page - 2)] + pages[1:], 36 * page)
    assert not mod._fused_geometry_supported(pages, 35 * page)
    geometry = object.__new__(mod.MooncakeGPUStore)
    geometry.num_segments, geometry.num_blocks, geometry.page_templates = 36, 3, pages
    geometry._prepare_fused_vectors()
    lengths = [page] * 36
    addresses = [base + page for base, _ in pages]
    assert geometry._fused_block_id(addresses, lengths) == 1
    assert geometry._fused_block_id(tuple(addresses), tuple(lengths)) == 1
    for broken_addresses, broken_lengths in (
        (addresses[:-1], lengths),
        ([addresses[0] + 1] + addresses[1:], lengths),
        (addresses[:4] + [addresses[4] + page] + addresses[5:], lengths),
        ([base + 3 * page for base, _ in pages], lengths),
        (addresses, lengths[:4] + [page - 2] + lengths[5:]),
    ):
        try:
            geometry._fused_block_id(broken_addresses, broken_lengths)
            raise AssertionError("invalid fused descriptor accepted")
        except ValueError:
            pass
    try:
        mod.Adapter(object(), {"cache_prefix": "bad", "gpu_store_int4": {"format": "int4"}})
        raise AssertionError("unversioned object namespace accepted")
    except ValueError:
        pass
    class FakeMooncake:
        def __init__(self): self.calls = []
        def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
            self.calls.append(("put", keys, addrs, sizes)); return [0] * len(keys)
        def batch_get_into_multi_buffers(self, keys, addrs, sizes):
            self.calls.append(("get", keys, addrs, sizes)); return [256, -704]
        def batch_is_exist(self, keys):
            return [-800 for _ in keys]
    store = object.__new__(mod.MooncakeGPUStore)
    store._underlying = FakeMooncake()
    store.lock = threading.RLock()
    store.local = threading.local()
    store.mode, store.device = "raw", "fake"
    store.route_verified, store.expected_endpoint = False, None
    store.proof_limit, store.proofs = 0, {}
    store.raw_bytes, store.payload_bytes, store.block_tokens, store.batch_size = 256, 256, 64, 8
    store.requested_restore_backend, store.get_batch_size, store.paged_restore = "original", 8, None
    store.get_stride = store.raw_bytes
    store.group_get_by_owner = False
    store.trace_begin = store.trace_end = None
    store.host_wire, store.h2d_events, store.get_destination = None, None, "device"
    store._validate_vectors = lambda addresses, sizes: 0
    seen = []
    store._event = lambda name, **fields: seen.append((name, fields))
    assert store.batch_put_from_multi_buffers(["a"], [[100]], [[256]], object()) == [0]
    assert store.batch_get_into_multi_buffers(["a", "b"], [[100], [200]], [[256], [256]]) == [256, -1]
    assert store._underlying.calls[0][2:] == ([[100]], [[256]])
    assert store._underlying.calls[1][2:] == ([[100], [200]], [[256], [256]])
    assert seen[-1][1]["hits"] == 1 and seen[-1][1]["misses"] == 1
    try:
        store.batch_is_exist(["a"])
        raise AssertionError("Mooncake exists error treated as cache miss")
    except RuntimeError:
        assert seen[-1][0] == "fatal_error"
    store.proof_limit = 1
    captured = []
    store._gather_one = lambda addresses, lengths: (0, bytes([addresses[0]]))
    store._verify_store_payload = lambda key, slot, payload: captured.append((key, payload))
    keys = [f"k{i}" for i in range(10)]
    store.batch_put_from_multi_buffers(keys, [[i] for i in range(10)], [[256]]*10, object())
    assert captured == [("k9", bytes([9]))]
    store.proofs.clear(); captured.clear()
    keys = [f"k{i}" for i in range(300)]
    store.batch_put_from_multi_buffers(keys, [[i % 256] for i in range(300)], [[256]]*300, object())
    assert captured == [("k299", bytes([43]))]
    # If bind fails before wire registration, close must still release Store.
    class FailedStream:
        def synchronize(self): raise RuntimeError("GPU stream failure")
    class Closable:
        def __init__(self): self.closed = False
        def close(self): self.closed = True
    partial = object.__new__(mod.MooncakeGPUStore)
    partial.lock, partial.closed, partial.stream = threading.RLock(), False, FailedStream()
    partial.wire_registered, partial.proofs, partial.fused_encoder = False, {}, None
    partial._underlying = Closable()
    try:
        partial.close()
        raise AssertionError("expected synchronization failure")
    except RuntimeError:
        assert partial._underlying.closed

    # Fused PUT must preserve request ordering, per-slot Store pointers, and
    # gather the selected source independently for the diagnostic proof.
    from contextlib import nullcontext
    class Stream:
        def __init__(self): self.syncs = 0
        def synchronize(self): self.syncs += 1
    class Encoder:
        def __init__(self): self.calls = []
        def encode(self, blocks): self.calls.append(list(blocks))
    class Payload:
        def cpu(self): return self
        def numpy(self): return self
        def tobytes(self): return b"encoded-payload"
    class Wire:
        def __getitem__(self, item): return Payload()
    stream_contexts = []
    mod.torch.cuda.stream = lambda stream: (stream_contexts.append(stream) or nullcontext())
    store.mode, store.encode_backend = "int4", "fused"
    store.native_plan, store.native_module = None, None
    store.fused_encoder, store.stream = Encoder(), Stream()
    store.batch_size, store.raw_bytes, store.payload_bytes = 2, 256, 68
    store.wire_ptr, store.wire = 4096, Wire()
    store.scratch = SimpleNamespace(view=lambda dtype: "source-scratch")
    store.codec = SimpleNamespace(quantize_into=lambda *args: None)
    mod.torch.bfloat16 = "bf16"
    store._views = lambda slot: (f"codes-{slot}", f"scales-{slot}")
    store._fused_block_id = lambda addresses, sizes: addresses[0]
    source_reads = []
    store._gather_one = lambda addresses, sizes: (source_reads.append(addresses[0]) or addresses[0], b"source")
    captured.clear(); store.proofs.clear(); store.proof_limit = 1
    store._verify_store_payload = lambda key, slot, payload: captured.append((key, slot, payload))
    store._underlying.calls.clear()
    result = store.batch_put_from_multi_buffers(["p0", "p1", "p2"], [[10], [20], [30]],
                                                 [[256], [256], [256]], object())
    assert result == [0, 0, 0]
    assert store.fused_encoder.calls == [[10, 20], [30]]
    # The only context switch is the optional diagnostic original codec.
    assert stream_contexts == [store.stream]
    assert source_reads == [30] and captured == [("p2", 0, b"encoded-payload")]
    assert store.proofs["p2"] == (b"source", b"encoded-payload")
    assert store._underlying.calls[0][2:] == ([[4096], [4352]], [[68], [68]])
    assert store._underlying.calls[1][2:] == ([[4096]], [[68]])
    for name, record in seen:
        if name == "put" and record.get("encode_backend") == "fused":
            parts = [record[key] for key in ("encode_validate_ms", "encode_submit_ms", "encode_wait_ms")]
            assert all(value >= 0 for value in parts)
            assert abs(sum(parts) - record["encode_gather_ms"]) < 1e-9

    class ChangedPayload(Payload):
        def tobytes(self): return b"changed-after-original-quantize"
    class ChangingWire:
        def __init__(self): self.reads = 0
        def __getitem__(self, item):
            self.reads += 1
            return Payload() if self.reads == 1 else ChangedPayload()
    store.wire = ChangingWire(); store.proofs.clear(); store._underlying.calls.clear()
    try:
        store.batch_put_from_multi_buffers(["bad"], [[40]], [[256]], object())
        raise AssertionError("mismatched fused payload was accepted")
    except RuntimeError as exc:
        assert "fused and original" in str(exc)
        assert not store._underlying.calls

    class Native:
        def __init__(self): self.calls = []
        def encode(self, plan, addrs, sizes, start, stop):
            self.calls.append((start, stop))
            return None if start == 0 else NotImplemented
    store.native_module, store.native_plan = Native(), object()
    store.proof_limit = 0
    store.wire = Wire(); store.fused_encoder.calls.clear(); seen.clear()
    assert store.batch_put_from_multi_buffers(["p0", "p1", "p2"], [[10], [20], [30]],
                                               [[256], [256], [256]], object()) == [0, 0, 0]
    assert store.native_module.calls == [(0, 2), (2, 3)]
    assert store.fused_encoder.calls == [[30]]
    records = [fields for kind, fields in seen if kind == "put"]
    assert [record["native_submit"] for record in records] == ["native", "python_fallback"]
    assert records[0]["encode_validate_ms"] is None and records[0]["encode_submit_ms"] is None
    assert abs(records[0]["encode_validate_submit_ms"] + records[0]["encode_wait_ms"]
               - records[0]["encode_gather_ms"]) < 1e-9
    assert records[1]["encode_validate_ms"] is not None and records[1]["encode_submit_ms"] is not None


def check_event_gate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); replay = root / "replay"; replay.mkdir()
        (replay/"summary.json").write_text('{"status":"complete"}')
        req = {"request_id":"r", "phase":"measured", "input_tokens":100,
               "historical_prefix_tokens":50, "first_token_ttft_s":.1, "e2e_s":1,
               "events":[{"data":{"id":"cmpl-r"}}]}
        (replay/"requests.jsonl").write_text(json.dumps(req)+"\n")
        engine="cmpl-r-0-abcdef12"
        sched=[{"event":"scheduler_hook_installed"},
               {"event":"forward_completed","request_id":engine,"prompt_tokens":100,
                "forward_start":40,"forward_end":100,"forward_prompt_tokens":60}]
        (root/"sched").write_text("\n".join(json.dumps(x) for x in sched))
        store=[{"event":"bound","backend":"real_mooncake_store","wire_format":"int4"},
               {"event":"provider_route","verified":True},
               {"event":"diagnostic_store_roundtrip","exact_payload_bytes_equal":True},
               {"event":"diagnostic_restored_bytes","independent_tensor_bytes_equal":True,
                "cpu_reference":{"all_restored_bytes_match_cpu":True,"error_bound_violations":0,
                                 "max_quant_level_difference":1,"max_scale_relative_difference":0.0}},
               {"event":"load_begin","pid":1,"load_id":1,"request_id":engine,"vllm_cached_tokens":0},
               {"event":"get","pid":1,"load_id":1,"request_id":engine,"hits":1,"keys":1,
                "misses":0,"returned_payload_bytes":68,"expected_payload_bytes":68,
                "restored_tokens":64,"underlying_ms":1,"restore_ms":2},
               {"event":"load_end","pid":1,"load_id":1,"request_id":engine,"error":None,"get_misses":0}]
        (root/"store").write_text("\n".join(json.dumps(x) for x in store))
        cmd=[sys.executable,str(HERE/"analyze_events.py"),str(replay),"--scheduler",str(root/"sched"),
             "--store",str(root/"store"),"--require-proof"]
        subprocess.run(cmd+["--out",str(root/"ok")],check=True,capture_output=True)
        joined=json.loads((root/"ok").read_text())
        assert joined["requests"][0]["store_restored_tokens"] == 64
        store[0]["encode_backend"] = "fused"
        (root/"store").write_text("\n".join(json.dumps(x) for x in store))
        assert subprocess.run(cmd+["--out",str(root/"no-fused-proof")],capture_output=True).returncode != 0
        store.insert(4, {"event":"diagnostic_fused_encode", "exact_original_gpu_payload":True})
        (root/"store").write_text("\n".join(json.dumps(x) for x in store))
        subprocess.run(cmd+["--out",str(root/"ok-fused")],check=True,capture_output=True)
        store[-2]["misses"]=1
        (root/"store").write_text("\n".join(json.dumps(x) for x in store))
        assert subprocess.run(cmd+["--out",str(root/"bad")],capture_output=True).returncode != 0


def check_discarded_pairing():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); ids=["a","b","c","d"]; paths=[]
        for mode in ("raw","compressed"):
            arm=root/mode; arm.mkdir()
            cfg=dict(mode=mode, trace_sha256="h", request_ids=ids, model="qwen",
                     physical_kv_bytes_declared=12, schedule="serial", gap_scale=0,
                     salt="session", seed=1, sampling={})
            (arm/"config.json").write_text(json.dumps(cfg))
            (arm/"summary.json").write_text('{"status":"complete"}')
            reqs=[]; evidence=[]
            for n, rid in enumerate(ids):
                phase="warmup" if n==0 else "measured"
                reqs.append(dict(request_id=rid,phase=phase,prompt_sha256=rid,max_tokens=1,
                    send_monotonic_ns=n*1000000000,end_monotonic_ns=(n+1)*1000000000,
                    first_token_ttft_s=.1,e2e_s=1.,output_token_ids=[1]))
                evidence.append(dict(request_id=rid,phase=phase,forward_prompt_tokens=10,
                    historical_prefix_forward_tokens=5,store_restored_tokens=64,
                    store_get_payload_bytes=68,store_get_underlying_ms=1,store_restore_ms=2,
                    store_put_payload_bytes=68,store_put_underlying_ms=1,store_encode_gather_ms=0))
            (arm/"requests.jsonl").write_text("\n".join(json.dumps(x) for x in reqs))
            checked=dict(requests=evidence,proof_required=False,provider={"expected_endpoint":"owner"},
                         bound={"wire_format":"raw" if mode=="raw" else "int4",
                                "active_bf16_bytes":6,"workspace_bytes":1,
                                "raw_object_bytes":256,"block_tokens":64})
            eventpath=root/(mode+"-checked"); eventpath.write_text(json.dumps(checked))
            paths.append((arm,eventpath))
        output=root/"paired"
        subprocess.run([sys.executable,str(HERE/"compare_store.py"),str(paths[0][0]),str(paths[1][0]),
                        "--raw-events",str(paths[0][1]),"--int4-events",str(paths[1][1]),
                        "--discard-measured","2","--out",str(output)],check=True,capture_output=True)
        result=json.loads(output.read_text())
        assert result["raw"]["measured_requests"]==1 and result["int4"]["measured_requests"]==1
        assert [row["included_in_summary"] for row in result["paired_requests"]] == [False,False,False,True]
        assert result["discarded_initial_measured_requests"]==2
        int4_checked = json.loads(paths[1][1].read_text())
        int4_checked["bound"]["workspace_bytes"] += 288
        paths[1][1].write_text(json.dumps(int4_checked))
        command=[sys.executable,str(HERE/"compare_store.py"),str(paths[0][0]),str(paths[1][0]),
                 "--raw-events",str(paths[0][1]),"--int4-events",str(paths[1][1])]
        assert subprocess.run(command+["--out",str(root/"unequal")],capture_output=True).returncode != 0
        assert subprocess.run(command+["--max-workspace-delta-bytes","287", "--out",str(root/"too-small")],
                              capture_output=True).returncode != 0
        subprocess.run(command+["--max-workspace-delta-bytes","288","--out",str(root/"allowed")],
                       check=True,capture_output=True)
        assert json.loads((root/"allowed").read_text())["gpu_workspace_int4_minus_raw_bytes"] == 288


def check_encoder_comparison():
    spec = importlib.util.spec_from_file_location("compare_encoders", HERE / "compare_encoders.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    requests = [{"send_monotonic_ns": 100*i, "end_monotonic_ns": 100*i+50,
                 "events": [{"data": {"id": f"cmpl-r{i}"}}]} for i in range(6)]
    proof = [
        {"event": "diagnostic_restored_bytes", "request_id": "cmpl-r3-0-a", "monotonic_ns": 320},
        {"event": "diagnostic_store_roundtrip", "request_id": "cmpl-r4-0-b", "monotonic_ns": 460},
        {"event": "diagnostic_fused_encode", "request_id": "cmpl-r3-0-a", "monotonic_ns": 520},
    ]
    result = compare.proof_in_measured_requests(requests, proof, 4)
    assert len(result) == 2
    assert result[0]["attributed_to_measured"] and not result[0]["timestamp_in_measured"]
    assert result[1]["timestamp_in_measured"] and not result[1]["attributed_to_measured"]
    batches = [{"event": "put", "keys": 1, "ok": 1, "raw_bytes": 1000,
                "encode_gather_ms": 2.0, "encode_backend": "fused"}]
    assert compare.put_stats(batches)[0]["validate_us_p50"] is None
    batches[0].update(encode_validate_ms=.2, encode_submit_ms=.3, encode_wait_ms=1.5)
    assert compare.put_stats(batches)[0]["wait_us_p50"] == 1500

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "workload").mkdir(); (root / "mooncake_adapter").mkdir()
        ids = [f"r{i}" for i in range(6)]
        for tag, backend in (("old", "original"), ("new", "fused")):
            replay = root / "workload" / f"run-realstore-{tag}"
            replay.mkdir()
            config = {"mode": "compressed", "trace_sha256": "same", "request_ids": ids,
                      "model": "qwen", "physical_kv_bytes_declared": 6,
                      "schedule": "serial", "gap_scale": 0, "salt": "session",
                      "seed": 1, "sampling": {}}
            (replay / "config.json").write_text(json.dumps(config))
            (replay / "summary.json").write_text('{"status":"complete"}')
            rows, observed = [], []
            for i, rid in enumerate(ids):
                phase = "warmup" if i < 2 else "measured"
                rows.append({"request_id": rid, "phase": phase, "status": "ok",
                             "prompt_sha256": rid, "max_tokens": 1, "output_token_ids": [1],
                             "first_token_ttft_s": 0.1, "e2e_s": .2,
                             "send_monotonic_ns": 100*i, "end_monotonic_ns": 100*i+50,
                             "events": [{"data": {"id": f"cmpl-{rid}"}}]})
                observed.append({"request_id": rid, "forward_prompt_tokens": 2,
                                 "store_restored_tokens": 64, "store_get_payload_bytes": 68,
                                 "store_put_payload_bytes": 68, "store_encode_gather_ms": .01})
            (replay / "requests.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            checked = {"bound": {"backend": "real_mooncake_store", "wire_format": "int4",
                                 "encode_backend": backend, "active_bf16_bytes": 6,
                                 "raw_object_bytes": 256, "wire_object_bytes": 68,
                                 "block_tokens": 64, "batch_size": 8,
                                 "workspace_bytes": 1000 + (288 if backend == "fused" else 0)},
                       "provider": {"verified": True, "expected_endpoint": "owner"}, "requests": observed}
            (root / "mooncake_adapter" / f"{tag}-checked.json").write_text(json.dumps(checked))
            event = {"event": "put", "keys": 1, "ok": 1, "raw_bytes": 256,
                     "encode_gather_ms": .01, "encode_backend": backend, "request_id": "cmpl-r4-0-a"}
            (root / "mooncake_adapter" / f"{tag}-int4-events.jsonl").write_text(json.dumps(event) + "\n")
        command = [sys.executable, str(HERE / "compare_encoders.py"), str(root),
                   "--original", "old", "--fused", "new"]
        output = root / "paired.json"
        subprocess.run(command + ["--expect-original-backend", "original", "--expect-fused-backend", "fused",
                                  "--fail-on-proof-in-measured-window", "--out", str(output)],
                       check=True, capture_output=True)
        summary = json.loads(output.read_text())["summary"]
        assert summary["measured"] == 2 and summary["fused_minus_original_workspace_bytes"] == 288
        assert summary["fused"]["by_batch_size_measured_requests"][0]["samples"] == 1
        assert subprocess.run(command + ["--expect-fused-backend", "original", "--out", str(root / "bad")],
                              capture_output=True).returncode != 0
        log = root / "mooncake_adapter" / "new-int4-events.jsonl"
        with log.open("a") as f:
            f.write(json.dumps({"event": "diagnostic_fused_encode", "request_id": "cmpl-r4-0-a", "monotonic_ns": 410}) + "\n")
        assert subprocess.run(command + ["--fail-on-proof-in-measured-window", "--out", str(root / "proof")],
                              capture_output=True).returncode != 0


if __name__ == "__main__":
    check_reference()
    check_factory_namespace()
    check_event_gate()
    check_discarded_pairing()
    check_encoder_comparison()
    print("CPU reference and namespace checks passed; no GPU/Store run")
