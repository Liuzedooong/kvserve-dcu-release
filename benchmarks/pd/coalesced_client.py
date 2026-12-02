"""TP2 P-hot/D-cold workload with one shared history and a 128-token suffix."""

import concurrent.futures
import hashlib
import json
import math
import os
import statistics
import time

from tokenizers import Tokenizer

from client_qwen import DECODE, PREFILL, generate, ready, stream

CONCURRENCY = int(os.environ.get("KVSERVE_PD_CONCURRENCY", "20"))
NEW_TOKENS = 128
SEED_CHUNK = 4096
ROOM_STRIDE = 1 << 26
# Historical protocol selectors: enable the matched optimized LC capabilities.
PROFILE_FLAGS = {"fp8-qsa-raw": 0, "mixhq-qsa-frame48": 191}
# Both arms keep the same room residue for the P/D transport experiments.
ROOM_BASE = 382
PARAGRAPH = (
    "Explain how large distributed systems route cached attention states "
    "across accelerator hosts under repeated questions. "
)


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def invoke(http, ids, salt, room, output):
    payload = dict(
        input_ids=ids,
        cache_salt=salt,
        bootstrap_host=os.environ["KVSERVE_PD_PREFILL_IP"],
        bootstrap_port=int(os.environ["KVSERVE_PD_BOOTSTRAP_PORT"]),
        bootstrap_room=room,
        sampling_params=dict(temperature=0, max_new_tokens=output, ignore_eos=True),
    )
    started = time.perf_counter_ns()
    sender = http.submit(generate, PREFILL, payload)
    receiver = http.submit(stream, payload)
    result, first, last, count = receiver.result()
    prefill = sender.result()
    done = time.perf_counter_ns()
    meta = result.get("meta_info", {})
    ids_out = result.get("output_ids", [])
    if (count != output or len(ids_out) != output or meta.get("prompt_tokens") != len(ids)
            or (meta.get("finish_reason") or {}).get("type") == "abort" or "error" in prefill):
        raise RuntimeError((room, len(ids), prefill, result))
    return dict(
        room=room,
        input_tokens=len(ids),
        output_tokens=count,
        output_ids=ids_out,
        input_sha256=fingerprint(ids),
        prefill_cached_tokens=prefill.get("meta_info", {}).get("cached_tokens"),
        decode_cached_tokens=meta.get("cached_tokens"),
        spec_verify_ct=meta.get("spec_verify_ct", 0),
        submit_ns=started,
        first_ns=first,
        last_ns=last,
        request_ms=(done-started)/1e6,
        ttft_ms=(first-started)/1e6,
        tpot_ms=(last-first)/max(1, count-1)/1e6,
    )


def main():
    length = int(os.environ["QWEN_TUNE_LENGTHS"])
    rounds = int(os.environ["KVSERVE_PD_ROUNDS"])
    warmups = int(os.environ["KVSERVE_PD_WARMUP_ROUNDS"])
    output = int(os.environ["KVSERVE_PD_OUTPUT"])
    profile = os.environ["QWEN_BENCH_PROFILE"]
    depth = length - NEW_TOKENS
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    source = tokenizer.encode(PARAGRAPH * 6000).ids
    if len(source) < length:
        raise ValueError(f"Tokenizer yielded {len(source)} IDs for a {length}-token input")
    prefix, suffix = source[:depth], source[depth:length-1]
    base = (time.time_ns() // 10000 * 4096) // ROOM_STRIDE * ROOM_STRIDE
    salt = f"coalesced-pd-{base}-{depth}"
    serial = 0

    def next_room():
        nonlocal serial
        serial += 1
        return base + serial * ROOM_STRIDE + PROFILE_FLAGS[profile] * 2048 + ROOM_BASE

    ready((PREFILL, DECODE), timeout=1800)
    emit("healthy", length=length, prefix_tokens=depth, new_input_tokens=NEW_TOKENS,
         prefill_prefix_cache=True, decode_prefix_cache=False)
    with (concurrent.futures.ThreadPoolExecutor(max_workers=2*CONCURRENCY) as http,
          concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as clients):
        for end in (*range(SEED_CHUNK, depth, SEED_CHUNK), depth):
            emit("seed", **invoke(http, prefix[:end], salt, next_room(), 1))
        for trial in range(warmups+rounds):
            # Uniquify the first suffix token to keep exactly 128 new tokens each round.
            prompts = [prefix + [1000+trial*CONCURRENCY+i] + suffix for i in range(CONCURRENCY)]
            started = time.perf_counter()
            jobs = [clients.submit(invoke, http, ids, salt, next_room(), output) for ids in prompts]
            rows = [job.result() for job in jobs]
            duration = time.perf_counter()-started
            hits = [r["prefill_cached_tokens"] for r in rows]
            if any(hit != depth for hit in hits):
                raise RuntimeError(("Prefill prefix hit mismatch", depth, hits))
            warmup = trial < warmups
            for index, row in enumerate(rows):
                emit("request", round=trial, index=index, warmup=warmup, **row)
            ttft = sorted(r["ttft_ms"] for r in rows)
            emit(
                "summary", round=trial, warmup=warmup, input_length=length,
                rooms=[r["room"] for r in rows], requests=len(rows),
                input_sha256=fingerprint(prompts), output_tokens=len(rows)*output,
                jct_s=duration, output_tok_s=len(rows)*output/duration,
                ttft_p50_ms=statistics.median(ttft), ttft_p95_ms=ttft[math.ceil(.95*len(ttft))-1],
                tpot_p50_ms=statistics.median(r["tpot_ms"] for r in rows),
                prefill_cached_tokens=sum(hits),
            )


if __name__ == "__main__":
    main()

