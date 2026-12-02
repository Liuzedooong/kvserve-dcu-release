"""Audit paired concurrent replays and join scheduler/cache evidence."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def pct(values, q):
    values = sorted(values)
    pos = (len(values)-1)*q
    left, right = math.floor(pos), math.ceil(pos)
    return values[left]*(right-pos) + values[right]*(pos-left) if left != right else values[left]

def arm(root, tag, kind):
    folder = root/"workload"/("run-"+tag)
    summary = json.loads((folder/"summary.json").read_text())
    requests = read(folder/"requests.jsonl")
    warmup=summary["warmup"]
    if (summary["status"] != "complete" or summary["peak_inflight"] < warmup
            or len(requests) != summary.get("rounds", 5)*warmup):
        raise ValueError(f"incomplete concurrent replay {tag}")
    paths = (root/"mooncake_adapter"/(tag+"-"+("raw" if kind=="raw" else "int4")+"-scheduler.jsonl"),
             root/"mooncake_adapter"/(tag+"-"+("raw" if kind=="raw" else "int4")+"-events.jsonl")) if tag.endswith(("store-raw","store-int4")) else (
             root/"gpu_l2"/(tag+"-scheduler.jsonl"), root/"gpu_l2"/(tag+"-l2.jsonl"))
    sched = read(paths[0])
    events = read(paths[1]) if paths[1].exists() else []
    if any(e["event"] in ("fatal_error", "fatal_gpu_error", "scheduler_observation_missing") for e in sched+events):
        raise ValueError(f"fatal or missing scheduler observation {tag}")
    if tag.endswith(("store-raw", "store-int4")) and any(
            e.get("event") == "get" and not e.get("request_id") for e in events):
        raise ValueError(f"Store GET lacks request ID in {tag}; enable TRACE_REQUESTS=1 for comparison")
    stems = {}
    for index, req in enumerate(requests):
        ids = {x["data"]["id"] for x in req["events"] if x.get("data",{}).get("id")}
        if len(ids) != 1 or req["status"] != "ok":
            raise ValueError("bad request")
        stems[ids.pop()+"-0"] = index
    joined = defaultdict(list)
    for event in sched+events:
        event_id = event.get("request_id")
        if not event_id:
            continue
        indices = [idx for stem, idx in stems.items() if event_id == stem or event_id.startswith(stem+"-")]
        if len(indices) != 1:
            raise ValueError(f"unmatched event {event_id}")
        joined[indices[0]].append(event)
    details = []
    for index, req in enumerate(requests):
        forward = [e for e in joined[index] if e["event"] == "forward_completed"]
        gets = [e for e in joined[index] if e["event"] == "get"]
        if not forward:
            raise ValueError(f"missing forward {req['request_id']}")
        details.append({"request_id":req["request_id"], "prompt_sha256":req["prompt_sha256"],
            "forward":sum(e["forward_prompt_tokens"] for e in forward),
            "historical_forward":sum(max(0,min(e["forward_end"],req["historical_prefix_tokens"]) -
                                         min(e["forward_start"],req["historical_prefix_tokens"])) for e in forward),
            "get_tokens":sum(e.get("restored_tokens",0) for e in gets),
            "get_misses":sum(e.get("misses",0) for e in gets),
            "get_bytes":sum(e.get("returned_payload_bytes",e.get("payload_bytes",0)) for e in gets),
            "ttft_s":req["first_token_ttft_s"], "jct_s":req["e2e_s"],
            "tokens":req["output_token_ids"], "cached_tokens":req["actual_cached_tokens"]})
    measured=details[warmup:]
    all_put=[e for e in events if e["event"]=="put"]
    bounds=[e for e in events if e["event"]=="bound"]
    result={**summary, "ttft_p95_s":pct([r["ttft_s"] for r in measured],.95),
            "jct_p95_s":pct([r["jct_s"] for r in measured],.95),
            "forward_tokens":sum(r["forward"] for r in measured),
            "historical_forward_tokens":sum(r["historical_forward"] for r in measured),
            "restored_tokens":sum(r["get_tokens"] for r in measured),
            "get_misses":sum(r["get_misses"] for r in measured),
            "get_bytes":sum(r["get_bytes"] for r in measured),
            "put_rejected":sum(e.get("rejected",0) for e in all_put),
            "put_errors":sum(e.get("keys",0)-e.get("ok",e.get("keys",0)) for e in all_put),
            "bound":bounds[0] if bounds else None}
    return result,details

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--suite",required=True)
    p.add_argument("--scenario", choices=("all", "store", "l2"), default="all")
    p.add_argument("--l2-int4-tag", help="separately retried L2 INT4 run tag")
    p.add_argument("--store-int4-tag", help="separately retried Store INT4 run tag")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result={}
    scenarios = ("store", "l2") if a.scenario == "all" else (a.scenario,)
    for scenario in scenarios:
        raw,rr=arm(a.root,a.suite+"-"+scenario+"-raw","raw")
        override = a.l2_int4_tag if scenario == "l2" else a.store_int4_tag
        int4_tag = override or a.suite+"-"+scenario+"-int4"
        compressed,cr=arm(a.root,int4_tag,"int4")
        if raw["trace_sha256"]!=compressed["trace_sha256"] or any(
            x["request_id"]!=y["request_id"] or x["prompt_sha256"]!=y["prompt_sha256"] for x,y in zip(rr,cr)):
            raise ValueError("input mismatch")
        result[scenario]={"raw":raw,"int4":compressed,
            "output_tokens_equal":sum(x["tokens"]==y["tokens"] for x,y in zip(rr[raw["warmup"]:],cr[compressed["warmup"]:])),
            "first_token_equal":sum(x["tokens"][:1]==y["tokens"][:1] for x,y in zip(rr[raw["warmup"]:],cr[compressed["warmup"]:])),
            "paired":list(zip(rr,cr))}
    a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:{"raw":v["raw"],"int4":v["int4"],
                         "output_tokens_equal":v["output_tokens_equal"]} for k,v in result.items()},indent=2))

if __name__=="__main__":
    main()
