#!/usr/bin/env python3
"""Validate real Mooncake request events and join actual scheduler work."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay", type=Path)
    p.add_argument("--scheduler", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-proof", action="store_true", help="require CPU full-byte diagnostic and verified provider")
    a = p.parse_args()
    if a.out.exists(): p.error("output already exists")
    if json.loads((a.replay/"summary.json").read_text())["status"] != "complete":
        raise ValueError("replay is incomplete")
    requests = read(a.replay/"requests.jsonl")
    scheduler, store = read(a.scheduler), read(a.store)
    if not any(e["event"] == "scheduler_hook_installed" for e in scheduler):
        raise ValueError("missing scheduler hook")
    if any(e["event"] == "scheduler_observation_missing" for e in scheduler):
        raise ValueError("missing scheduler observation")
    if any(e["event"] == "fatal_error" for e in store):
        raise ValueError("Store adapter reported fatal error")
    bound = [e for e in store if e["event"] == "bound"]
    if len(bound) != 1 or bound[0].get("backend") != "real_mooncake_store":
        raise ValueError("missing or ambiguous real Store bind")
    if any(e["event"] == "put" and e["ok"] != e["keys"] for e in store):
        raise ValueError("partial underlying Store PUT")
    route = [e for e in store if e["event"] == "provider_route"]
    if not route or not all(e["verified"] for e in route):
        raise ValueError("expected Store provider was not verified")
    if a.require_proof:
        payload = [e for e in store if e["event"] == "diagnostic_store_roundtrip"]
        proof = [e for e in store if e["event"] == "diagnostic_restored_bytes"]
        if not payload or not all(e["exact_payload_bytes_equal"] for e in payload):
            raise ValueError("actual Store payload byte proof missing/failed")
        if not proof or not all(e["independent_tensor_bytes_equal"] for e in proof):
            raise ValueError("independent restored tensor proof missing/failed")
        mode = bound[0]["wire_format"]
        flags = (("all_raw_bytes_equal",) if mode == "raw" else
                 ("all_restored_bytes_match_cpu",))
        if not all(all(e["cpu_reference"].get(flag) is True for flag in flags) for e in proof):
            raise ValueError("complete CPU reference proof missing/failed")
        if mode == "int4" and not all(e["cpu_reference"].get("error_bound_violations") == 0
                                      and e["cpu_reference"].get("max_quant_level_difference", 2) <= 1
                                      and e["cpu_reference"].get("max_scale_relative_difference", 1) <= 1e-6
                                      for e in proof):
            raise ValueError("quantization differs beyond the CPU reference error bound")
        if bound[0].get("encode_backend") == "fused":
            fused = [e for e in store if e["event"] == "diagnostic_fused_encode"]
            if not fused or not all(e.get("exact_original_gpu_payload") is True for e in fused):
                raise ValueError("fused payload was not exactly verified against the original GPU codec")
    loads = defaultdict(list)
    for e in store:
        if e["event"] in ("load_begin", "get", "load_end"):
            if e.get("load_id") is None or not e.get("request_id"):
                raise ValueError("Store load event lacks identity")
            loads[(e["pid"], e["load_id"])].append(e)
    for key, events in loads.items():
        kinds = [e["event"] for e in events]
        if len(kinds) < 3 or kinds[0] != "load_begin" or kinds[-1] != "load_end" or any(k != "get" for k in kinds[1:-1]):
            raise ValueError(f"incomplete Store load {key}")
        if len({e["request_id"] for e in events}) != 1 or events[-1]["error"] or events[-1]["get_misses"]:
            raise ValueError(f"failed Store load {key}")
        for e in events[1:-1]:
            if e["hits"] != e["keys"] or e["misses"] or e["returned_payload_bytes"] != e["hits"]*e["expected_payload_bytes"]:
                raise ValueError(f"wrong Store GET result {key}")
    if not loads:
        raise ValueError("no true Store GET occurred")

    response_ids = []
    for req in requests:
        ids = {v["data"]["id"] for v in req["events"] if v.get("data", {}).get("id")}
        if len(ids) != 1: raise ValueError("ambiguous SSE response ID")
        response_ids.append(ids.pop())
    stems = [rid + "-0" for rid in response_ids]
    if len(set(stems)) != len(stems): raise ValueError("duplicate response IDs")
    ids = {e["request_id"] for e in scheduler + store if e.get("request_id")}
    mapping = {}
    for event_id in ids:
        matches = [i for i, stem in enumerate(stems) if event_id == stem or event_id.startswith(stem+"-")]
        if len(matches) == 1: mapping[event_id] = matches[0]
        elif len(matches) > 1: raise ValueError("ambiguous engine request ID")
    if ids - set(mapping): raise ValueError("event log contains unrelated request IDs")
    grouped = defaultdict(list)
    for e in scheduler + store:
        if e.get("request_id") in mapping: grouped[mapping[e["request_id"]]].append(e)
    joined = []
    for index, req in enumerate(requests):
        events = grouped[index]
        forward = [e for e in events if e["event"] == "forward_completed"]
        if not forward or any(e["prompt_tokens"] != req["input_tokens"] for e in forward):
            raise ValueError(f"missing/mismatched forward for {req['request_id']}")
        gets = [e for e in events if e["event"] == "get"]
        puts = [e for e in events if e["event"] == "put"]
        prefix = req["historical_prefix_tokens"]
        joined.append(dict(request_id=req["request_id"], phase=req["phase"],
            forward_prompt_tokens=sum(e["forward_prompt_tokens"] for e in forward),
            historical_prefix_forward_tokens=sum(max(0, min(e["forward_end"], prefix)-min(e["forward_start"], prefix)) for e in forward),
            store_restored_tokens=sum(e["restored_tokens"] for e in gets),
            store_get_payload_bytes=sum(e["returned_payload_bytes"] for e in gets),
            store_get_underlying_ms=sum(e["underlying_ms"] for e in gets),
            store_restore_ms=sum(e["restore_ms"] for e in gets),
            store_put_payload_bytes=sum(e["payload_bytes"] for e in puts),
            store_put_underlying_ms=sum(e["underlying_ms"] for e in puts),
            store_encode_gather_ms=sum(e.get("encode_gather_ms", 0) for e in puts),
            l1_tokens_at_store_load=[e.get("vllm_cached_tokens") for e in events if e["event"] == "load_begin"],
            first_token_ttft_s=req["first_token_ttft_s"], e2e_s=req["e2e_s"]))
    result = dict(requests=joined, bound=bound[0], provider=route[0], loads=len(loads),
                  proof_required=a.require_proof,
                  notes=["underlying GET byte count is logical payload, not physical network traffic",
                         "underlying time includes post-call device fence, but excludes upstream request scheduling",
                         "diagnostic CPU proof can add request latency; do not use its smoke for performance"])
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "requests"}, indent=2))


if __name__ == "__main__": main()
