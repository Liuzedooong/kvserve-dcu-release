"""Run the fixed quality comparison in the delivery SGLang image."""

from hashlib import sha256
from pathlib import Path
import fcntl
import importlib.util
import os

from eval_common import (OUTPUT, PACKAGE, prepare_routing, read, read_compression,
                         run_arm, status, summarize, write_json)
from quality_inputs import check_model, load
from scoring import score
from sglang_quality import COMPRESSED_RID, run_quality_scheduler


def validate_release(release):
    root = Path(importlib.util.find_spec("sglang").origin).parent / "srt"
    for name, expected in release["source_hashes"].items():
        file = root / name
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Installed SGLang source differs from the delivery image: {name}")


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
        routing = prepare_routing(engine.tokenizer_manager.tokenizer, rows, config)
        native = run_arm(engine, rows, config, "native", routing, generate)
        compressed = run_arm(engine, rows, config, "compressed", routing, generate)
        write_json(OUTPUT / "report.json", summarize(config, rows, native, compressed, "sglang"))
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
