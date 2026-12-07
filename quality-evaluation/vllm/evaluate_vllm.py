"""Use the original HYGON vLLM prefill capture/replay boundary with shared codecs."""

from hashlib import sha256
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from cache_snapshot import save_atomic
from check_runtime import check_runtime
from eval_common import (OUTPUT, PACKAGE, prepare_routing, read, read_compression,
                         run_arm, status, summarize, write_json)
from quality_codec import FixedCodec
from quality_inputs import check_model, load
from quality_worker import wave_path
from scoring import score


RANKS = set(range(4))


def request_batch(engine, rows, arm, max_tokens, folder=None):
    from vllm import SamplingParams

    samples = {row["sample_id"]: {"tokens": len(row["tokens"]), "fingerprint": row["token_sha256"]}
               for row in rows}
    engine.reset_prefix_cache()
    engine.collective_rpc("quality_configure", args=({"samples": samples, "arm": arm, "folder": folder},))
    prompts = [{"prompt_token_ids": row["tokens"], "cache_salt": uuid4().hex} for row in rows]
    params = [SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=20261027,
                             extra_args={"quality_sample_id": row["sample_id"]}) for row in rows]
    try:
        answers = engine.generate(prompts, params, use_tqdm=False)
        records = engine.collective_rpc("quality_results")
    finally:
        engine.collective_rpc("quality_configure", args=(None,))

    if len(answers) != len(rows) or len(records) != 4 or {r["rank"] for r in records} != RANKS:
        raise ValueError(f"Incomplete vLLM response for {arm}")
    return answers, records


def check_request(row, request, records):
    sid = row["sample_id"]
    tokens = row["tokens"]
    if request.prompt_token_ids != tokens or len(request.outputs) != 1:
        raise ValueError(f"Wrong vLLM response for {sid}")
    for record in records:
        steps = record["prefill"][sid]
        if (sum(step["tokens"] for step in steps) != len(tokens)
                or any(step["gpu_ms"] <= 0 or step["request_id"].split("-", 1)[0] != request.request_id
                       for step in steps)):
            raise ValueError(f"Incomplete prefill for {sid}/rank{record['rank']}")


def prepare_packets(engine, wave, config, routing, folder):
    # The capture arm generates two tokens at most, enough to reach the
    # prefill/decode boundary. Only the final replay responses are scored.
    captured, records = request_batch(engine, wave, "capture", 2, folder)
    codec = FixedCodec(config["preset"], PACKAGE / "src" / "lc.so", folder)
    for row, request in zip(wave, captured):
        check_request(row, request, records)
        sid, length = row["sample_id"], len(row["tokens"])
        for rank in sorted(RANKS):
            path = wave_path(folder, "captured", sid, rank)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if (payload["rank"], payload["prompt_tokens"], payload["main_layers"], payload["gdn_layers"]) != (
                    rank, length, 12, 36):
                raise ValueError(f"Wrong capture for {sid}/rank{rank}")
            values, receipt = codec.restore(payload["entries"], routing[sid], rank, length)
            entries = [{**entry, "data": value} for entry, value in zip(payload["entries"], values)]
            receipt.update(sample_id=sid, rank=rank, prompt_tokens=length, main_layers=12, gdn_layers=36)
            save_atomic({"entries": entries, "receipt": receipt}, wave_path(folder, "restored", sid, rank))
            path.unlink()


def generate(engine, wave, config, arm, routing):
    if arm == "compressed":
        predicted = 65000 * sum(len(row["tokens"]) for row in wave) + (96 << 20) * len(wave)
        if shutil.disk_usage(OUTPUT).free < 2 * predicted + (4 << 30):
            raise ValueError("Insufficient output filesystem space for this vLLM replay batch")
        with TemporaryDirectory(prefix="vllm-wave-", dir=OUTPUT / "scratch") as temp:
            folder = Path(temp)
            prepare_packets(engine, wave, config, routing, folder)
            replies, records = request_batch(engine, wave, arm, config["max_output_tokens"], folder)
    else:
        replies, records = request_batch(engine, wave, arm, config["max_output_tokens"])

    answers = {}
    for row, request in zip(wave, replies):
        check_request(row, request, records)
        sid = row["sample_id"]
        result = request.outputs[0]
        if result.finish_reason not in ("stop", "length"):
            raise ValueError(f"Invalid vLLM finish reason for {sid}: {result.finish_reason}")
        pred, value = score(result.text, row, config["scorer"])
        tokens = list(result.token_ids)
        answer = {"sample_id": sid, "token_sha256": row["token_sha256"], "text": result.text,
                  "tokens": tokens, "finish_reason": result.finish_reason, "completion_tokens": len(tokens),
                  "predicted": pred, "score": value, "max_scheduled_requests": max(r["peak"] for r in records)}
        if arm == "compressed":
            folder = OUTPUT / "receipts" / sid
            folder.mkdir(exist_ok=True)
            for rank in RANKS:
                (folder / f"rank{rank}.json").unlink(missing_ok=True)
            for record in records:
                if sid in record["receipts"]:
                    write_json(folder / f"rank{record['rank']}.json", record["receipts"][sid])
            answer["compression"] = read_compression(row, answer, config, routing[sid])
        answers[sid] = answer
    return answers


def main():
    config, rows = load(PACKAGE / "configs" / f"{os.environ['EVAL_DATASET']}.json",
                        Path("/cohort/prepared.json"), Path("/data"))
    limit = int(os.environ["EVAL_LIMIT"])
    if limit > len(rows):
        raise ValueError(f"Sample limit exceeds the {len(rows)} evaluation inputs")
    if limit:
        rows = rows[:limit]

    release = read(PACKAGE / "vllm" / "release.json")
    runtime = Path("/work/runtime")
    check_runtime(runtime, release)
    for module in ("vllm", "vllm_hcu"):
        if Path(importlib.util.find_spec(module).origin).resolve() != (runtime / module / "__init__.py").resolve():
            raise ValueError(f"Loaded {module} differs from the HYGON runtime mount")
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

    from vllm import LLM

    if torch.version.hip is None or torch.cuda.device_count() != 4:
        raise ValueError("Expected four HYGON devices for vLLM TP4")
    torch.set_num_threads(6)
    (OUTPUT / "scratch").mkdir(exist_ok=True)
    (OUTPUT / "receipts").mkdir(exist_ok=True)
    status("loading_model", runtime=release["version"])
    engine = LLM(model="/model", trust_remote_code=True, tensor_parallel_size=4, enforce_eager=True,
                 enable_expert_parallel=True, moe_backend="aiter", engram_config={"cpu_offload": True},
                 kv_cache_dtype="auto", enable_prefix_caching=True, max_model_len=config["context_tokens"],
                 max_num_seqs=max(config["native_batch"], config["replay_batch"]),
                 max_num_batched_tokens=8192, gpu_memory_utilization=0.80,
                 worker_extension_cls="quality_worker.QualityWorker", async_scheduling=False, seed=20261027)
    if set(engine.collective_rpc("quality_install")) != RANKS:
        raise ValueError("The expected four vLLM cache workers did not initialize")
    routing = prepare_routing(engine.get_tokenizer(), rows, config)
    native = run_arm(engine, rows, config, "native", routing, generate)
    compressed = run_arm(engine, rows, config, "compressed", routing, generate)
    write_json(OUTPUT / "report.json", summarize(config, rows, native, compressed, "vllm"))
    status("complete", completed=len(rows), report="report.json")


if __name__ == "__main__":
    os.umask(0o007)
    with (OUTPUT / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as error:
            status("failed", error=str(error))
            raise
