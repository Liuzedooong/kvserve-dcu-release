"""Shared files, routing, and reports for both evaluation backends."""

from collections import Counter
from pathlib import Path
from statistics import mean
import json


OUTPUT = Path("/work")
PACKAGE = Path("/evaluation")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def batches(rows, size, context):
    budget = max(65536, 2 * context)
    batch, count = [], 0
    for row in rows:
        n = len(row["tokens"])
        if batch and (len(batch) == size or count + n > budget):
            yield batch
            batch, count = [], 0
        batch.append(row)
        count += n
    if batch:
        yield batch


def status(stage, **fields):
    write_json(OUTPUT / "status.json", {"stage": stage, **fields})
    print(stage, fields, flush=True)


def read_compression(row, answer, config, route):
    sid = row["sample_id"]
    folder = OUTPUT / "receipts" / sid
    receipts = [read(file) for file in sorted(folder.glob("rank*.json"))]
    if not receipts and answer["completion_tokens"] <= 1 and answer["finish_reason"] == "stop":
        return {"applied": False, "reason": "finished_in_prefill", "raw_bytes": 0, "compressed_bytes": 0}
    length = len(row["tokens"])
    if len(receipts) != 4 or {r["rank"] for r in receipts} != set(range(4)) or any(
        r["sample_id"] != sid or r["prompt_tokens"] != length or not r["before_first_decode"]
        or r["main_layers"] != 12 or r["gdn_layers"] != 36 for r in receipts
    ):
        raise ValueError(f"Missing full-prefill cache writeback on one or more ranks for {sid}")
    expected_mode = "mixhq-kv-4bit-2bit" if route["mode"] == "explicit-range" else "uniform-kv-4bit"
    expected_high = round(length * config["preset"]["high_permille"] / 1000) if route["mode"] == "explicit-range" else length
    if any((r["route"], r["high_tokens"]) != (expected_mode, expected_high) for r in receipts):
        raise ValueError(f"Rank receipts disagree with the fixed preset for {sid}")
    return {"applied": True, "route": expected_mode, "high_tokens": expected_high,
            "raw_bytes": sum(r["raw_bytes"] for r in receipts),
            "compressed_bytes": sum(r["compressed_bytes"] for r in receipts), "ranks": receipts}


def run_arm(engine, rows, config, arm, routing, generate):
    folder = OUTPUT / arm
    folder.mkdir(exist_ok=True)
    answers = {}
    cap = config["native_batch"] if arm == "native" else config["replay_batch"]
    for i, wave in enumerate(batches(rows, cap, config["context_tokens"]), 1):
        path = folder / f"{i:04d}.json"
        if path.exists():
            result = read(path)
            expected = {r["sample_id"]: r["token_sha256"] for r in wave}
            if {sid: r["token_sha256"] for sid, r in result.items()} != expected:
                raise ValueError(f"Wrong saved inputs for {arm} batch {i}")
        else:
            status(f"generating_{arm}", wave=i, batch=len(wave), completed=len(answers), total=len(rows))
            result = generate(engine, wave, config, arm, routing)
            write_json(path, result)
        answers.update(result)
    return answers


def summarize(config, rows, native, compressed, engine):
    def metric(group):
        ids = [row["sample_id"] for row in group]
        before = [native[sid]["score"] for sid in ids]
        after = [compressed[sid]["score"] for sid in ids]
        packets = [compressed[sid]["compression"] for sid in ids]
        raw = sum(p["raw_bytes"] for p in packets)
        wire = sum(p["compressed_bytes"] for p in packets)
        result = {"n": len(ids), "native_score": mean(before) * 100, "compressed_score": mean(after) * 100,
                  "delta_pp": (mean(after) - mean(before)) * 100, "raw_bytes": raw, "compressed_bytes": wire,
                  "encoded_state_ratio": raw / wire if wire else None,
                  "routes": dict(Counter(p.get("route", p.get("reason")) for p in packets)),
                  "call_completion": dict(Counter(compressed[sid]["finish_reason"] for sid in ids)),
                  "first_token_differences": sum(native[sid]["tokens"][:1] != compressed[sid]["tokens"][:1] for sid in ids)}
        if config["scorer"] != "mrcr":
            result.update(native_correct=sum(before), compressed_correct=sum(after))
        return result

    report = {"dataset": config["dataset"], "full_cohort": len(rows) == config["questions"],
              "preset": config["preset"], "native_source": f"paired_{engine}",
              "byte_scope": "encoded main K/V and live GDN recurrent/conv only", **metric(rows)}
    if config["scorer"] == "mrcr":
        report["by_needles"] = {}
        for n in (2, 4, 8):
            group = [row for row in rows if row["needles"] == n]
            if group:
                report["by_needles"][str(n)] = metric(group)
    return report


def prepare_routing(tokenizer, rows, config):
    if config["scorer"] == "mrcr":
        from turnref_policy import tier_policy

        routing = tier_policy(tokenizer, rows, Path("/data"))
        for row in rows:
            route = routing[row["sample_id"]]
            length = len(row["tokens"])
            if route["mode"] == "explicit-range" and route["minimum_tokens"] > round(length * config["preset"]["high_permille"] / 1000):
                route.update(mode="uniform16", reason="required-range-exceeds-high-tier-budget")
    else:
        routing = {r["sample_id"]: {"mode": "uniform16"} for r in rows}
    for row in rows:
        routing[row["sample_id"]].update(length=len(row["tokens"]), token_sha256=row["token_sha256"])
    write_json(OUTPUT / "routing.json", routing)
    return routing
