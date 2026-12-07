#!/usr/bin/env python3
"""Pair two completed replay arms and their validated runtime-event joins."""
import argparse
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    a, b = math.floor(pos), math.ceil(pos)
    return values[a] if a == b else values[a] * (b-pos) + values[b] * (pos-a)


def read_arm(path, event_path, expected_mode):
    config = read_json(path / "config.json")
    summary = read_json(path / "summary.json")
    requests = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    event = read_json(event_path)
    if summary["status"] != "complete" or config["mode"] != expected_mode:
        raise ValueError(f"invalid or incomplete {expected_mode} arm")
    if [r["request_id"] for r in requests] != config["request_ids"]:
        raise ValueError("request order disagrees with replay config")
    if [r["request_id"] for r in event["requests"]] != config["request_ids"]:
        raise ValueError("joined events do not match replay request order")
    return config, requests, event


def summary(requests, events):
    measured = [(r, e) for r, e in zip(requests, events["requests"]) if r["phase"] == "measured"]
    if not measured:
        raise ValueError("no measured requests")
    wall = (measured[-1][0]["end_monotonic_ns"] - measured[0][0]["send_monotonic_ns"]) / 1e9
    if wall <= 0:
        raise ValueError("invalid measured wall time")
    ttft = [r["first_token_ttft_s"] for r, _ in measured]
    jct = [r["e2e_s"] for r, _ in measured]
    if any(x is None for x in ttft + jct):
        raise ValueError("missing TTFT or JCT")
    return dict(measured_requests=len(measured), measured_wall_s=wall,
                throughput_requests_per_s=len(measured)/wall,
                ttft_p50_s=percentile(ttft, .5), ttft_p95_s=percentile(ttft, .95),
                jct_p50_s=percentile(jct, .5), jct_p95_s=percentile(jct, .95),
                prompt_tokens=sum(r["input_tokens"] for r, _ in measured),
                server_cached_tokens=sum(r["actual_cached_tokens"] for r, _ in measured),
                forward_prompt_tokens=sum(e["forward_prompt_tokens"] for _, e in measured),
                historical_prefix_forward_tokens=sum(e["historical_prefix_forward_tokens"] for _, e in measured),
                l2_restored_tokens=sum(e["l2_restored_tokens"] for _, e in measured))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("compressed", type=Path)
    parser.add_argument("--raw-events", type=Path, required=True)
    parser.add_argument("--compressed-events", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    raw, rr, re = read_arm(args.raw, args.raw_events, "raw")
    comp, cr, ce = read_arm(args.compressed, args.compressed_events, "compressed")
    required_match = ("trace_sha256", "request_ids", "model", "physical_kv_bytes_declared", "schedule",
                      "gap_scale", "salt", "seed", "sampling")
    differences = {key: [raw[key], comp[key]] for key in required_match if raw[key] != comp[key]}
    if differences:
        raise ValueError(f"unmatched replay parameters: {differences}")
    paired = []
    for r, c, x, y in zip(rr, cr, re["requests"], ce["requests"]):
        if (r["prompt_sha256"], r["max_tokens"]) != (c["prompt_sha256"], c["max_tokens"]):
            raise ValueError(f"different prompt or output length for {r['request_id']}")
        paired.append(dict(request_id=r["request_id"], phase=r["phase"],
            raw_ttft_s=r["first_token_ttft_s"], compressed_ttft_s=c["first_token_ttft_s"],
            raw_jct_s=r["e2e_s"], compressed_jct_s=c["e2e_s"],
            raw_cached_tokens=r["actual_cached_tokens"], compressed_cached_tokens=c["actual_cached_tokens"],
            raw_forward_prompt_tokens=x["forward_prompt_tokens"],
            compressed_forward_prompt_tokens=y["forward_prompt_tokens"],
            raw_historical_prefix_forward_tokens=x["historical_prefix_forward_tokens"],
            compressed_historical_prefix_forward_tokens=y["historical_prefix_forward_tokens"],
            compressed_l2_restored_tokens=y["l2_restored_tokens"],
            first_token_equal=r["output_token_ids"][:1] == c["output_token_ids"][:1],
            all_output_tokens_equal=r["output_token_ids"] == c["output_token_ids"]))
    measured = [r for r in paired if r["phase"] == "measured"]
    result = dict(raw=summary(rr, re), compressed=summary(cr, ce),
        declared_gpu_kv_budget_bytes=raw["physical_kv_bytes_declared"],
        first_token_equal=sum(r["first_token_equal"] for r in measured),
        all_output_tokens_equal=sum(r["all_output_tokens_equal"] for r in measured),
        compressed_l2_bound=ce.get("l2_bound"), paired_requests=paired,
        caveats=["budget equality is declared; inspect per-arm GPU allocation evidence",
                 "L2 includes L1 copies and their overlap is not measured",
                 "L2 restored tokens count transfer work and may include repeats",
                 "continuation equality does not measure task accuracy"])
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "paired_requests"}, indent=2))


if __name__ == "__main__":
    main()
