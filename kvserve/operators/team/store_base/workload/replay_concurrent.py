"""Warm up session prefixes, then submit four matched concurrent waves."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from replay import run_one, file_sha

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--concurrency", type=int, choices=(8, 16), default=8)
    p.add_argument("--turns", type=int, default=5,
                   help="2 for quick integration smoke, 5 for full matched study")
    a = p.parse_args()
    if not 2 <= a.turns <= 5:
        p.error("turns must be within [2, 5]")
    rows = [json.loads(line) for line in a.trace.open()]
    ranks = sorted({row["session_rank"] for row in rows})[:8]
    chosen = [row for row in rows if row["session_rank"] in ranks and row["request_index"] < a.turns]
    if a.concurrency == 16:
        duplicates = []
        for row in chosen:
            clone = dict(row)
            clone["session_rank"] += 1000
            clone["session_id"] += ":replica"
            clone["request_id"] += ":replica"
            clone["cache_salt"] += ":replica"
            duplicates.append(clone)
        chosen.extend(duplicates)
    chosen.sort(key=lambda row: (row["request_index"], row["session_rank"]))
    if len(chosen) != a.turns*a.concurrency or len(ranks) != 8:
        raise ValueError("expected five turns per session")
    a.out.mkdir()
    output = []
    def execute(row):
        return run_one(row, a.url, "qwen3-8b", 1800, 0, "session", 20261116)
    for row in chosen[:a.concurrency]:
        output.append(execute(row))
        if output[-1]["status"] != "ok":
            raise RuntimeError(str(output[-1]["error"]))
    start = time.monotonic_ns()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for turn in range(1, a.turns):
            batch = chosen[turn*a.concurrency:(turn+1)*a.concurrency]
            output.extend(pool.map(execute, batch))
            if any(row["status"] != "ok" for row in output[-a.concurrency:]):
                raise RuntimeError(str([(r["request_id"], r["error"]) for r in output[-a.concurrency:] if r["status"] != "ok"]))
    end = time.monotonic_ns()
    with (a.out / "requests.jsonl").open("x") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    measured = output[a.concurrency:]
    points = sorted([(r["send_monotonic_ns"], 1) for r in measured] +
                    [(r["end_monotonic_ns"], -1) for r in measured])
    active = maximum = 0
    for _, delta in points:
        active += delta
        maximum = max(maximum, active)
    if maximum < a.concurrency:
        raise RuntimeError(f"only observed {maximum} concurrent requests")
    summary = {"status":"complete", "warmup":a.concurrency, "measured":len(measured),
        "concurrency":a.concurrency, "rounds":a.turns,
        "replicated_sessions":a.concurrency-8,
        "peak_inflight":maximum, "wall_s":(end-start)/1e9,
        "throughput_requests_per_s":len(measured)*1e9/(end-start),
        "ttft_p50_s":statistics.median(r["first_token_ttft_s"] for r in measured),
        "jct_p50_s":statistics.median(r["e2e_s"] for r in measured),
        "cached_tokens":sum(r["actual_cached_tokens"] for r in measured),
        "prompt_tokens":sum(r["input_tokens"] for r in measured),
        "request_ids":[r["request_id"] for r in output], "trace_sha256":file_sha(a.trace)}
    (a.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
