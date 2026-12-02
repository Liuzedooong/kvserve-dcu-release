"""Replay the vLLM handoff trace through SGLang's native SSE endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time

from urllib.request import Request, urlopen

import os
MODEL = 'http://127.0.0.1:'+os.environ.get('KVSERVE_PORT','18888')

def fetch(url, payload, timeout):
    return urlopen(Request(url, json.dumps(payload).encode(),
                           headers={'Content-Type': 'application/json'}), timeout=timeout)


def run_one(row, namespace):
    params = {"temperature": 0, "max_new_tokens": row["max_tokens"],
              "sampling_seed": 20261116, "ignore_eos": True}
    body = {"input_ids": row["input_ids"], "stream": True, "sampling_params": params,
            "cache_salt": "corrected-ssd-hbm-native-v2-20261118:" + namespace + ":" + row["cache_salt"], "rid": row["request_id"]}
    start = time.monotonic_ns()
    first = None
    final = None
    token_frames = []
    last_count = 0
    finished = False
    with fetch(MODEL + "/generate", body, timeout=7200) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                finished = True
                break
            result = json.loads(data)
            if result.get("error"):
                raise RuntimeError(result["error"])
            final = result
            count = len(result.get("output_ids") or [])
            if count < last_count:
                raise RuntimeError("Non-cumulative SSE output IDs")
            if count > last_count:
                stamp = time.monotonic_ns()
                token_frames.append({"received_ns": stamp, "cumulative_tokens": count})
                if first is None:
                    first = stamp
                last_count = count
    end = time.monotonic_ns()
    if not (finished and first is not None and final):
        raise RuntimeError(f"Incomplete SSE output for {row['request_id']}")
    meta = final["meta_info"]
    if (meta["completion_tokens"], meta["prompt_tokens"]) != (row["max_tokens"], row["input_tokens"]):
        raise RuntimeError(meta)
    if meta["finish_reason"]["type"] != "length":
        raise RuntimeError(meta["finish_reason"])
    assert last_count == row["max_tokens"] and token_frames
    last = token_frames[-1]["received_ns"]
    tiers = meta.get("cached_tokens_details") or {}
    return {"request_id": row["request_id"], "turn": row["request_index"],
            "server_rid": meta["id"], "input_tokens": meta["prompt_tokens"], "output_tokens": meta["completion_tokens"],
            "actual_cached_tokens": meta["cached_tokens"], "cache": tiers,
            "external_reported_tokens": tiers.get("host", 0),
            "historical_prefix_tokens": row["historical_prefix_tokens"],
            "started_ns": start, "ended_ns": end,
            "first_token_ns": first, "last_token_ns": last,
            "token_frames": token_frames, "first_frame_tokens": token_frames[0]["cumulative_tokens"],
            "tpot_s": (last-first)/1e9/(meta["completion_tokens"]-1),
            "stream_close_after_last_token_s": (end-last)/1e9,
            "ttft_s": (first-start)/1e9, "jct_s": (end-start)/1e9, "output_ids":final["output_ids"]}


def percentile95(numbers):
    return sorted(numbers)[math.ceil(.95 * len(numbers)) - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--force-storage","--force-remote",dest="force_remote",action="store_true")
    parser.add_argument("--concurrency", type=int, choices=[8, 16], required=True)
    parser.add_argument("--sessions",type=int,choices=[8,16,32],default=None)
    parser.add_argument("--rounds",type=int,choices=[1,4],default=4)
    parser.add_argument("--input-cap",type=int,choices=[4096,8192],default=None)
    args = parser.parse_args()
    sessions=args.sessions or args.concurrency
    trace_bytes = args.trace.read_bytes()
    rows = [json.loads(line) for line in trace_bytes.splitlines()]
    ranks = sorted({row["session_rank"] for row in rows})[:8]
    chosen = [row for row in rows if row["session_rank"] in ranks and row["request_index"] < args.rounds+1]
    if args.input_cap:
        adjusted=[]
        for row in chosen:
            turn=row['request_index'];base_n=row['input_tokens']-18*turn
            suffix=row['input_ids'][base_n:]
            ids=row['input_ids'][:args.input_cap]+suffix
            adjusted.append({**row,'input_ids':ids,'input_tokens':len(ids),
                'historical_prefix_tokens':args.input_cap+18*(turn-1) if turn else 0})
        chosen=adjusted
    base=list(chosen)
    if sessions%8:raise ValueError("Session count must be a multiple of eight")
    for replica in range(1,sessions//8):
        chosen.extend([{**row,"session_rank":row["session_rank"]+1000*replica,
            "request_id":row["request_id"]+f":replica{replica}",
            "cache_salt":row["cache_salt"]+f":replica{replica}"} for row in base])
    chosen.sort(key=lambda row:(row["request_index"],row["session_rank"]))
    if len(chosen)!=(args.rounds+1)*sessions:raise ValueError("Expected five turns per session")
    expanded_hash=hashlib.sha256(json.dumps(chosen,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    args.out.mkdir()
    steps = []
    processed = []
    with (args.out / "requests.jsonl").open("x", buffering=1) as records, \
            ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        seed_rows=chosen[:sessions]
        warm_results=pool.map(lambda row:run_one(row,args.out.name),seed_rows)
        for row,result in zip(seed_rows,warm_results):
            records.write(json.dumps(result) + "\n")
            print("warm:", row["session_rank"], result["input_tokens"], result["ttft_s"], flush=True)
        if args.force_remote:
            with urlopen(Request(MODEL+"/flush_cache?timeout=25",b"{}",headers={"Content-Type":"application/json"}),timeout=40) as response:
                assert response.read().decode().startswith("Cache flushed.")
        wall_start = time.monotonic_ns()
        for turn in range(1,args.rounds+1):
            if args.force_remote and turn > 1:
                with urlopen(Request(MODEL+"/flush_cache?timeout=25",b"{}",headers={"Content-Type":"application/json"}),timeout=40) as response:
                    assert response.read().decode().startswith("Cache flushed.")
            start = time.monotonic_ns()
            stop = (turn+1) * sessions
            for result in pool.map(lambda row: run_one(row, args.out.name),
                                   chosen[turn * sessions:stop]):
                processed.append(result)
                records.write(json.dumps(result) + "\n")
            wall_elapsed = (time.monotonic_ns() - start) / 1e9
            wave = processed[-sessions:]
            step = {"turn": turn, "wall_s": wall_elapsed,
                    "external_reported_tokens": sum(item["external_reported_tokens"] for item in wave)}
            steps.append(step)
            print("wave:", json.dumps(step), flush=True)
        wall_end = time.monotonic_ns()

    wall = (wall_end - wall_start) / 1e9
    output = sum(item["output_tokens"] for item in processed)
    result = {"count": len(processed), "concurrency": args.concurrency,
              "warm_concurrent":True,"session_count":sessions,"rounds":args.rounds,"input_cap":args.input_cap,"forced_storage":args.force_remote,"expanded_trace_sha256":expanded_hash,
              "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
              "wall_s": wall, "wall_start_ns":wall_start, "wall_end_ns":wall_end,
              "requests_per_s": len(processed)/wall, "output_tokens_per_s": output/wall,
              "ttft_p50_s": median(item["ttft_s"] for item in processed),
              "ttft_p95_s": percentile95([item["ttft_s"] for item in processed]),
              "jct_p50_s": median(item["jct_s"] for item in processed),
              "cached_tokens": sum(item["actual_cached_tokens"] for item in processed),
              "external_reported_tokens": sum(item["external_reported_tokens"] for item in processed),
              "prompt_min": min(item["input_tokens"] for item in processed),
              "prompt_max": max(item["input_tokens"] for item in processed),
              "waves": steps}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
