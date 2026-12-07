"""Run the fixed quality comparison in the delivery SGLang image."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import fcntl
import importlib.util
import json
import os

from quality_inputs import check_model, load
from scoring import score
from sglang_quality import COMPRESSED_RID, OUTPUT, PACKAGE, run_quality_scheduler, write_json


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


def validate_release(release):
    root = Path(importlib.util.find_spec("sglang").origin).parent / "srt"
    for name, expected in release["source_hashes"].items():
        file = root / name
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Installed SGLang source differs from the delivery image: {name}")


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


def generate(engine, wave, config, arm, routing):
    prefix = COMPRESSED_RID if arm == "compressed" else "quality-native-"
    ids = {prefix + row["sample_id"]: row for row in wave}
    if arm == "compressed":
        for row in wave:
            folder = OUTPUT / "receipts" / row["sample_id"]
            folder.mkdir(exist_ok=True)
            for rank in range(4):
                (folder / f"rank{rank}.json").unlink(missing_ok=True)
    replies = engine.generate(input_ids=[row["tokens"] for row in wave], rid=list(ids),
                              sampling_params={"temperature": 0.0, "max_new_tokens": config["max_output_tokens"]})
    if {reply["meta_info"]["id"] for reply in replies} != ids.keys() or len(replies) != len(wave):
        raise ValueError("SGLang returned a different set of request IDs")
    results = {}
    for reply in replies:
        meta = reply["meta_info"]
        row = ids[meta["id"]]
        sid = row["sample_id"]
        finish = meta["finish_reason"]["type"]
        if finish not in ("stop", "length") or meta["prompt_tokens"] != len(row["tokens"]):
            raise ValueError(f"Invalid finished SGLang response for {sid}: {meta}")
        pred, correct = score(reply["text"], row, config["scorer"])
        answer = {"sample_id": sid, "token_sha256": row["token_sha256"], "text": reply["text"],
                  "tokens": reply["output_ids"], "finish_reason": finish,
                  "completion_tokens": meta["completion_tokens"], "predicted": pred, "score": correct}
        if arm == "compressed":
            if meta["num_retractions"]:
                raise ValueError(f"Compressed request was retracted: {sid}")
            answer["compression"] = read_compression(row, answer, config, routing[sid])
        results[sid] = answer
    return results


def run_arm(engine, rows, config, arm, routing):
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


def summarize(config, rows, native, compressed):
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
              "preset": config["preset"], "native_source": "paired_sglang",
              "byte_scope": "encoded main K/V and live GDN recurrent/conv only", **metric(rows)}
    if config["scorer"] == "mrcr":
        report["by_needles"] = {}
        for n in (2, 4, 8):
            group = [row for row in rows if row["needles"] == n]
            if group:
                report["by_needles"][str(n)] = metric(group)
    return report


def main():
    dataset = os.environ["EVAL_DATASET"]
    limit = int(os.environ["EVAL_LIMIT"])
    config, rows = load(PACKAGE / "configs" / f"{dataset}.json", Path("/cohort/prepared.json"), Path("/data"))
    if limit > len(rows):
        raise ValueError(f"Sample limit exceeds the {len(rows)} evaluation inputs")
    if limit:
        rows = rows[:limit]
    release = read(PACKAGE / "configs" / "release.json")
    validate_release(release)
    check_model(Path("/model"))
    plan = {"config": config, "sample_ids": [r["sample_id"] for r in rows], "release": release,
            "package_sha256": sha256((PACKAGE / "SHA256SUMS").read_bytes()).hexdigest()}
    path = OUTPUT / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Use a new output directory for changed evaluation inputs or code")
    write_json(path, plan)
    if (OUTPUT / "report.json").exists():
        status("complete", report="report.json")
        return

    from sglang.srt.entrypoints.engine import Engine

    class QualityEngine(Engine):
        run_scheduler_process_func = staticmethod(run_quality_scheduler)

    (OUTPUT / "scratch").mkdir(exist_ok=True)
    (OUTPUT / "receipts").mkdir(exist_ok=True)
    status("loading_model", runtime=release["version"])
    engine = QualityEngine(
        model_path="/model", trust_remote_code=True, tp_size=4, ep_size=4, dp_size=1,
        quantization="slimquant_w4a8_marlin", dtype="bfloat16", kv_cache_dtype="bfloat16",
        mamba_ssm_dtype="float32", attention_backend="fa3", moe_runner_backend="triton",
        disable_custom_all_reduce=True, ple_offload_embedding=True,
        context_length=config["context_tokens"], page_size=64, chunked_prefill_size=8192,
        max_prefill_tokens=8192, max_running_requests=max(config["native_batch"], config["replay_batch"]),
        mem_fraction_static=0.90, max_mamba_cache_size=112, schedule_policy="fcfs", random_seed=20261027,
        disable_radix_cache=True, disable_overlap_schedule=True, enable_mixed_chunk=False,
        disable_cuda_graph=True, disable_prefill_cuda_graph=True, skip_server_warmup=True,
        watchdog_timeout=1800, log_level="info",
    )
    try:
        if config["scorer"] == "mrcr":
            from turnref_policy import tier_policy

            routing = tier_policy(engine.tokenizer_manager.tokenizer, rows, Path("/data"))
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
        native = run_arm(engine, rows, config, "native", routing)
        compressed = run_arm(engine, rows, config, "compressed", routing)
        write_json(OUTPUT / "report.json", summarize(config, rows, native, compressed))
        status("complete", completed=len(rows), report="report.json")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    os.umask(0o007)
    with (OUTPUT / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as error:
            status("failed", error=str(error))
            raise
