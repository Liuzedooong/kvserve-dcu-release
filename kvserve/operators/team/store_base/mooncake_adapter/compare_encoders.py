"""Compare original and fused INT4 Store runs with identical model work."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read(root, tag):
    store = root / "mooncake_adapter"
    replay = root / "workload" / f"run-realstore-{tag}"
    with (replay / "config.json").open() as f:
        config = json.load(f)
    with (store / f"{tag}-checked.json").open() as f:
        verified = json.load(f)
    requests = lines(replay / "requests.jsonl")
    with (replay / "summary.json").open() as f:
        summary = json.load(f)
    if (summary.get("status") != "complete" or config.get("mode") != "compressed"
            or verified.get("bound", {}).get("backend") != "real_mooncake_store"
            or verified.get("bound", {}).get("wire_format") != "int4"
            or verified.get("provider", {}).get("verified") is not True
            or [r["request_id"] for r in requests] != config["request_ids"]
            or any(r.get("status") != "ok" for r in requests)):
        raise ValueError(f"invalid or incomplete INT4 Store run {tag}")
    return config, verified, requests, lines(store / f"{tag}-int4-events.jsonl")


def put_stats(events):
    buckets = defaultdict(list)
    for entry in events:
        if entry["event"] != "put":
            continue
        if entry["ok"] != entry["keys"] or entry.get("raw_native_passthrough"):
            raise ValueError("invalid INT4 PUT batch")
        if entry["encode_gather_ms"] <= 0:
            raise ValueError("missing encoder timing")
        backend = entry.get("encode_backend", "original")
        buckets[(backend, entry.get("native_submit", "disabled"), entry["keys"])].append(entry)
    return [{"backend": backend, "native_submit": native_submit, "blocks": count, "samples": len(samples),
             "encode_us_p50": median(e["encode_gather_ms"] for e in samples) * 1000,
             "effective_gb_s_p50": median(e["raw_bytes"] / e["encode_gather_ms"] / 1e6 for e in samples),
             "total_encode_ms": sum(e["encode_gather_ms"] for e in samples),
             "validate_us_p50": median(e["encode_validate_ms"] for e in samples) * 1000
                 if all(e.get("encode_validate_ms") is not None for e in samples) else None,
             "submit_us_p50": median(e["encode_submit_ms"] for e in samples) * 1000
                 if all(e.get("encode_submit_ms") is not None for e in samples) else None,
             "validate_submit_us_p50": median(e["encode_validate_submit_ms"] for e in samples) * 1000
                 if all(e.get("encode_validate_submit_ms") is not None for e in samples) else None,
             "wait_us_p50": median(e["encode_wait_ms"] for e in samples) * 1000
                 if all(e.get("encode_wait_ms") is not None for e in samples) else None}
            for (backend, native_submit, count), samples in sorted(buckets.items())]


def response_stems(requests):
    stems = []
    for request in requests:
        response_ids = {e["data"]["id"] for e in request.get("events", [])
                        if e.get("data", {}).get("id")}
        if len(response_ids) != 1:
            raise ValueError("ambiguous measured request response ID")
        stems.append(response_ids.pop() + "-0")
    return stems


def proof_in_measured_requests(requests, events, warmup_count):
    """Report proof events attributed to, or timestamped inside, measured requests.

    Each timestamp is emitted after that diagnostic step. Request identity also
    detects a proof that completed just outside its own HTTP interval. The log
    does not contain start times for every diagnostic step, so a false result
    is not a complete proof that no earlier asynchronous work overlapped.
    """
    measured = requests[warmup_count:]
    windows = [(r["send_monotonic_ns"], r["end_monotonic_ns"]) for r in measured]
    stems = response_stems(measured)
    found = []
    for entry in events:
        if not entry.get("event", "").startswith("diagnostic_"):
            continue
        event_id = entry.get("request_id") or ""
        timestamp = entry.get("monotonic_ns")
        attributed = any(event_id == stem or event_id.startswith(stem + "-") for stem in stems)
        inside = timestamp is not None and any(start <= timestamp <= end for start, end in windows)
        if attributed or inside:
            found.append({"event": entry["event"], "request_id": event_id,
                          "attributed_to_measured": attributed, "timestamp_in_measured": inside})
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", required=True)
    parser.add_argument("--fused", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-original-backend", choices=("original", "fused"))
    parser.add_argument("--expect-fused-backend", choices=("original", "fused"))
    parser.add_argument("--fail-on-proof-in-measured-window", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists")
    original = read(args.root, args.original)
    fused = read(args.root, args.fused)
    for name, arm, expected in (("original", original, args.expect_original_backend),
                                ("fused", fused, args.expect_fused_backend)):
        if expected is None:
            continue
        actual = arm[1]["bound"].get("encode_backend", "original")
        puts = [e for e in arm[3] if e["event"] == "put"]
        if (actual != expected or not puts
                or any(e.get("encode_backend", "original") != expected for e in puts)):
            raise ValueError(f"{name} arm failed expected backend {expected}")
    for key in ("trace_sha256", "request_ids", "model", "physical_kv_bytes_declared", "schedule", "gap_scale", "salt", "seed", "sampling"):
        if original[0][key] != fused[0][key]:
            raise ValueError(f"replay differs in {key}")
    for key in ("active_bf16_bytes", "raw_object_bytes", "wire_object_bytes", "block_tokens", "batch_size"):
        if original[1]["bound"][key] != fused[1]["bound"][key]:
            raise ValueError(f"bound geometry differs in {key}")
    if original[1]["provider"]["expected_endpoint"] != fused[1]["provider"]["expected_endpoint"]:
        raise ValueError("different Store owner")
    rows = []
    for index, (old, new, old_obs, new_obs) in enumerate(zip(original[2], fused[2], original[1]["requests"], fused[1]["requests"], strict=True)):
        for key in ("request_id", "prompt_sha256", "max_tokens"):
            if old[key] != new[key]:
                raise ValueError(f"request differs in {key}")
        if (old_obs["request_id"] != old["request_id"] or new_obs["request_id"] != new["request_id"]
                or old.get("phase") != new.get("phase")):
            raise ValueError(f"request observation is misaligned at replay order {index}")
        work = ("forward_prompt_tokens", "store_restored_tokens", "store_get_payload_bytes", "store_put_payload_bytes")
        if any(old_obs[k] != new_obs[k] for k in work):
            raise ValueError(f"different work counters at replay order {index}")
        if len(old["output_token_ids"]) != old["max_tokens"] or len(new["output_token_ids"]) != new["max_tokens"]:
            raise ValueError(f"incomplete model output at replay order {index}")
        rows.append({"order": index, "request_id": old["request_id"], "included": index >= 4,
                     "token_ids_equal": old["output_token_ids"] == new["output_token_ids"],
                     "original_ttft_s": old["first_token_ttft_s"], "fused_ttft_s": new["first_token_ttft_s"],
                     "original_jct_s": old["e2e_s"], "fused_jct_s": new["e2e_s"],
                     "original_encode_ms": old_obs["store_encode_gather_ms"],
                     "fused_encode_ms": new_obs["store_encode_gather_ms"],
                     **{k: old_obs[k] for k in work}})
    measured = [row for row in rows if row["included"]]
    if not measured:
        raise ValueError("no measured requests after the first four")
    arms = {"original": original, "fused": fused}
    proof = {name: proof_in_measured_requests(data[2], data[3], 4) for name, data in arms.items()}
    if args.fail_on_proof_in_measured_window and any(proof.values()):
        raise ValueError("diagnostic proof was present in a measured request window")
    def measured_puts(data):
        stems = response_stems(data[2][4:])
        return [e for e in data[3] if e.get("event") == "put" and
                any((e.get("request_id") or "") == stem or
                    (e.get("request_id") or "").startswith(stem + "-") for stem in stems)]
    result = {"requests": rows, "summary": {
        "measured": len(measured), "token_ids_equal_all": sum(x["token_ids_equal"] for x in rows),
        "proof_events_in_measured_window": proof,
        "proof_window_limit": "diagnostic timestamps are completion points; cross-request overlap without logged start times may be missed",
        "fused_minus_original_workspace_bytes": fused[1]["bound"]["workspace_bytes"] - original[1]["bound"]["workspace_bytes"],
        "restored_tokens_measured": sum(x["store_restored_tokens"] for x in measured),
        "forward_prompt_tokens_measured": sum(x["forward_prompt_tokens"] for x in measured),
        **{name: {"ttft_p50_s": median(x[f"{name}_ttft_s"] for x in measured),
                  "jct_p50_s": median(x[f"{name}_jct_s"] for x in measured),
                  "encode_all_ms": sum(x[f"{name}_encode_ms"] for x in rows),
                  "encode_measured_ms": sum(x[f"{name}_encode_ms"] for x in measured),
                  "by_batch_size": put_stats(data[3]),
                  "by_batch_size_measured_requests": put_stats(measured_puts(data))}
           for name, data in arms.items()}}}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
