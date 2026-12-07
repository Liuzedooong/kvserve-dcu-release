#!/usr/bin/env python3
"""Join scheduler and optional GPU L2 events to one serial replay arm."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def response_id(request):
    found = {item["data"]["id"] for item in request["events"]
             if isinstance(item.get("data"), dict) and item["data"].get("id")}
    if len(found) != 1:
        raise ValueError(f"ambiguous or absent response ID for {request['request_id']}: {found}")
    return found.pop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path, help="directory with requests.jsonl and summary.json")
    parser.add_argument("--scheduler", type=Path, required=True)
    parser.add_argument("--l2", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output file already exists")
    if json.loads((args.replay / "summary.json").read_text())["status"] != "complete":
        raise ValueError("replay is not complete")
    requests = rows(args.replay / "requests.jsonl")
    sched = rows(args.scheduler)
    l2 = rows(args.l2) if args.l2 else []
    if not any(e["event"] == "scheduler_hook_installed" for e in sched):
        raise ValueError("scheduler installation event missing")
    if any(e["event"] == "scheduler_observation_missing" for e in sched):
        raise ValueError("one or more scheduled executions lack observation")
    if args.l2:
        if any(e["event"] == "fatal_gpu_error" for e in l2):
            raise ValueError("GPU L2 reported a fatal error")
        checks = [e for e in l2 if e["event"] == "scatter_self_check"]
        if (len(checks) != 1 or not all(checks[0].get(k) is True for k in
                ("target_readback_ok", "tensor_kv_sentinels_ok", "neighbors_unchanged", "target_restored"))):
            raise ValueError("GPU scatter and adjacent-block self-check missing or failed")
        codec = [e for e in l2 if e["event"] == "codec_self_check"]
        if len(codec) != 1 or not all(codec[0].get(k) is True for k in ("codes_ok", "scale_ok", "decode_ok")):
            raise ValueError("GPU INT4 reference self-check missing or failed")
        decisions = [e for e in l2 if e["event"] == "scheduler_decision"]
        if not decisions:
            raise ValueError("same-process scheduler decision hook produced no events")
        if any(e["event"] == "put" and e.get("rejected", 0) for e in l2):
            raise ValueError("L2 PUT rejected for lack of capacity; comparison invalid")
        loads_by_id = defaultdict(list)
        for e in l2:
            if e["event"] in ("load_begin", "get", "load_end"):
                if e.get("load_id") is None or not e.get("request_id"):
                    raise ValueError("load or GET event lacks request/load ID")
                loads_by_id[(e["pid"], e["load_id"])].append(e)
        for load_key, load_events in loads_by_id.items():
            if [e["event"] for e in load_events] != ["load_begin", "get", "load_end"]:
                raise ValueError(f"incomplete or split GPU load {load_key}")
            begin, get, end = load_events
            if (len({e["request_id"] for e in load_events}) != 1 or end.get("error")
                    or end.get("get_calls") != 1 or end.get("get_misses") != 0
                    or get.get("misses") != 0 or get.get("hits", 0) <= 0
                    or end.get("get_hits") != get.get("hits")):
                raise ValueError(f"GPU load failed or its accounting disagrees: {load_key}")
        if not loads_by_id:
            raise ValueError("no actual successful GPU L2 GET occurred")
    response_ids = [response_id(req) for req in requests]
    if len(set(response_ids)) != len(response_ids):
        raise ValueError("duplicate SSE response ID")
    stems = [rid + "-0" for rid in response_ids]
    event_ids = {e["request_id"] for e in sched + l2 if e.get("request_id")}
    mapping = {}
    for event_id in event_ids:
        matches = [i for i, stem in enumerate(stems)
                   if event_id == stem or event_id.startswith(stem + "-")]
        if len(matches) == 1:
            mapping[event_id] = matches[0]
        elif len(matches) > 1:
            raise ValueError(f"ambiguous engine ID {event_id}")
    grouped = defaultdict(list)
    for event in sched + l2:
        if event.get("request_id") in mapping:
            grouped[mapping[event["request_id"]]].append(event)

    output_rows = []
    for index, (req, response) in enumerate(zip(requests, response_ids)):
        events = grouped[index]
        forward = [event for event in events if event["event"] == "forward_completed"]
        if not forward:
            raise ValueError(f"no scheduler forward event for {req['request_id']} ({response})")
        if any(event["prompt_tokens"] != req["input_tokens"] for event in forward):
            raise ValueError(f"prompt length mismatch for {req['request_id']}")
        historical = req["historical_prefix_tokens"]
        historical_forward = sum(max(0, min(e["forward_end"], historical)
                                     - min(e["forward_start"], historical)) for e in forward)
        get = [event for event in events if event["event"] == "get"]
        loads = [event for event in events if event["event"] == "load_begin"]
        output_rows.append(dict(
            request_id=req["request_id"], response_id=response, phase=req["phase"],
            engine_request_ids=sorted({e["request_id"] for e in events if e.get("request_id")}),
            input_tokens=req["input_tokens"], historical_prefix_tokens=historical,
            engine_reported_cached_tokens=req["actual_cached_tokens"],
            forward_prompt_tokens=sum(e["forward_prompt_tokens"] for e in forward),
            historical_prefix_forward_tokens=historical_forward,
            forward_intervals=[[e["forward_start"], e["forward_end"]] for e in forward
                               if e["forward_prompt_tokens"]],
            l2_restored_tokens=sum(e["restored_tokens"] for e in get) if args.l2 else 0,
            l2_get_calls=len(get),
            l1_tokens_at_l2_load=[e.get("vllm_cached_tokens") for e in loads],
            first_token_ttft_s=req["first_token_ttft_s"], e2e_s=req["e2e_s"]))
    unmatched = sorted(event_ids - set(mapping))
    if unmatched:
        raise ValueError(f"event log contains unrelated engine request IDs: {unmatched[:5]}")
    bounds = [event for event in l2 if event["event"] == "bound"]
    if args.l2 and len(bounds) != 1:
        raise ValueError(f"expected one bound event, found {len(bounds)}")
    if args.l2 and any(event["pid"] != bounds[0]["pid"] for event in decisions):
        raise ValueError("scheduler and GPU L2 are not in the same process")
    measured = [row for row in output_rows if row["phase"] == "measured"]
    data = dict(requests=output_rows, measured_requests=len(measured),
                measured_forward_prompt_tokens=sum(row["forward_prompt_tokens"] for row in measured),
                measured_historical_prefix_forward_tokens=sum(row["historical_prefix_forward_tokens"]
                                                               for row in measured),
                measured_l2_restored_tokens=sum(row["l2_restored_tokens"] for row in measured),
                l2_bound=bounds[0] if bounds else None,
                caveats=["forward token counts include repeated execution",
                         "budget reserve is an allowance; native GPU metadata and allocator use require runtime validation",
                         "L2 is inclusive; overlap with L1 is not measured",
                         "continuation comparison is not task accuracy"])
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in data.items() if key != "requests"}, indent=2))


if __name__ == "__main__":
    main()
