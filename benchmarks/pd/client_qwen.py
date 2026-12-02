import os
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

from tokenizers import Tokenizer

PREFILL = "http://12.6.14.38:40202"
DECODE = "http://12.6.14.39:40203"
REFERENCE = "http://12.6.14.38:39993"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PASSAGES = (
    "Explain how the ordering of writes and reads affects performance and correctness in distributed systems. ",
    "Compare simple experiments that measure the cost of moving cached tensors between two accelerator hosts. ",
    "Summarize the tradeoffs between bandwidth and latency in a shared network and give a concrete example. ",
    "Describe how to evaluate a performance change with a baseline and repeated measurements. ",
)


def request(base, path, payload=None, timeout=600):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        return OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", errors="replace")
        room = payload.get("bootstrap_room") if isinstance(payload, dict) else None
        raise RuntimeError(f"{base}{path} room={room}: HTTP {exc.code}: {body}") from exc


def ready(bases, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            for base in bases:
                with request(base, "/model_info", timeout=2):
                    pass
        except OSError:
            time.sleep(5)
        else:
            return
    raise TimeoutError("Two-node SGLang health check failed")


def generate(base, payload):
    with request(base, "/generate", payload) as response:
        return json.load(response)


def stream(payload):
    first = last = None
    result = None
    count = 0
    token_times = []
    with request(DECODE, "/generate", payload | {"stream": True}) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            result = json.loads(raw)
            if "error" in result:
                raise RuntimeError(result)
            tokens = result.get("meta_info", {}).get("completion_tokens", 0)
            if tokens > count:
                last = time.perf_counter_ns()
                if first is None:
                    first = last
                token_times.append((tokens,last))
                count = tokens
    if first is None:
        raise RuntimeError(f"No decode tokens: {result!r}")
    result['client_token_times'] = token_times
    return result, first, last, count


def run(pool, tokens, output_tokens, room, context):
    payload = {
        "input_ids": tokens,
        "bootstrap_host": "12.6.14.38",
        "bootstrap_port": 40204,
        "bootstrap_room": room,
        "sampling_params": {
            "temperature": 0, "max_new_tokens": output_tokens, "ignore_eos": True
        },
    }
    start = time.perf_counter_ns()
    prefill = pool.submit(generate, PREFILL, payload)
    decode = pool.submit(stream, payload)
    result, first, last, count = decode.result()
    prefill_result = prefill.result()
    elapsed = time.perf_counter_ns() - start
    if (count != output_tokens or len(result.get("output_ids", [])) != output_tokens
            or (result.get("meta_info", {}).get("finish_reason") or {}).get("type") == "abort"
            or "error" in prefill_result):
        raise RuntimeError((prefill_result, result))
    return {
        **context, "room": room, "input_tokens": len(tokens), "output_tokens": count,
        "ttft_ms": (first - start) / 1e6,
        "tpot_ms": (last - first) / max(1, count - 1) / 1e6,
        "request_ms": elapsed / 1e6, "prefill": prefill_result, "decode": result,
    }


def main():
    mode = sys.argv[1]
    if mode not in {"reference", "smoke", "debug", "full", "paired"}:
        raise ValueError(mode)
    ready((REFERENCE,) if mode == "reference" else (PREFILL, DECODE))
    print(json.dumps({"event": "healthy", "mode": mode}), flush=True)
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    room = (time.time_ns() // 1000) * 100
    lengths = (256, 257, 1025, 4096, 16384) if mode != "full" else (1024, 4096, 16384)
    if mode == "paired":
        lengths = (1025, 4096, 16384)
    if mode == "debug":
        lengths = (256,)
    repeats, requests, output = (1, 1, 10) if mode != "full" else (3, 20, 32)
    if mode == "paired":
        repeats, requests, output = 3, 5, 10
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        if os.environ.get("QWEN_PD_CALIBRATE") == "1":
            sample = ("Describe the biological differences between deciduous and evergreen trees. " * 40)
            prompt = tokenizer.encode(sample).ids[:256]
            room += 1
            row = run(pool, prompt, 3, room, {"event": "calibration", "warmup": True})
            print(json.dumps(row, ensure_ascii=False), flush=True)
        for run_index in range(1, repeats + 1):
            for length in lengths:
                records = []
                for index in range(requests + 1):
                    warmup = index == 0
                    paragraph = PASSAGES[index % len(PASSAGES)]
                    prefix = f"Passage {index}. " + paragraph
                    prompt = tokenizer.encode(prefix + paragraph * (length // 8 + 1)).ids[:length]
                    if len(prompt) != length:
                        raise RuntimeError(f"Could not build {length}-token prompt")
                    if mode == "reference":
                        result = generate(REFERENCE, {"input_ids": prompt, "sampling_params": {
                            "temperature": 0, "max_new_tokens": output, "ignore_eos": True,
                        }})
                        if len(result.get("output_ids", [])) != output:
                            raise RuntimeError(result)
                        print(json.dumps({"event": "reference", "length": length, "index": index,
                                          "output_ids": result["output_ids"], "text": result["text"]}), flush=True)
                        continue
                    room += 1
                    row = run(pool, prompt, output, room, {
                        "event": "request", "run": run_index,
                        "index": index, "warmup": warmup,
                    })
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if not warmup:
                        records.append(row)
                if mode == "reference":
                    continue
                total_ms = sum(row["request_ms"] for row in records)
                print(json.dumps({
                    "event": "summary", "run": run_index, "length": length,
                    "requests": requests, "jct_ms": total_ms,
                    "output_tok_s": 1000 * requests * output / total_ms,
                    "ttft_p50_ms": statistics.median(row["ttft_ms"] for row in records),
                    "ttft_p95_ms": sorted(row["ttft_ms"] for row in records)[(95 * requests + 99) // 100 - 1],
                    "tpot_p50_ms": statistics.median(row["tpot_ms"] for row in records),
                }), flush=True)



def run_pipeline_study(only_long=False):
    ready((PREFILL, DECODE))
    print(json.dumps({"event": "healthy", "mode": "pipeline"}), flush=True)
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    room = (time.time_ns() // 1000) * 100
    sizes = (16384,) if only_long else (4096, 16384)
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=16) as http,
        concurrent.futures.ThreadPoolExecutor(max_workers=8) as clients,
    ):
        for length in sizes:
            def batch(concurrency, pipeline, repeat, warmup=False):
                nonlocal room
                requests = []
                for index in range(concurrency):
                    room += 1
                    if room % 2 != pipeline:
                        room += 1
                    paragraph = PASSAGES[index % len(PASSAGES)]
                    prompt = tokenizer.encode(
                        f"Request {index}. " + paragraph * (length // 8 + 1)
                    ).ids[:length]
                    assert len(prompt) == length
                    requests.append((prompt, room, {
                        "event": "request", "repeat": repeat, "index": index,
                        "warmup": warmup, "concurrency": concurrency, "pipeline": pipeline,
                    }))
                start = time.perf_counter()
                futures = [clients.submit(run, http, prompt, 10, rid, context)
                           for prompt, rid, context in requests]
                results = [future.result() for future in futures]
                elapsed = time.perf_counter() - start
                for row in results:
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                print(json.dumps({
                    "event": "batch", "length": length, "concurrency": concurrency,
                    "pipeline": pipeline, "warmup": warmup, "repeat": repeat,
                    "seconds": elapsed, "output_tok_s": 10 * concurrency / elapsed,
                }), flush=True)

            if only_long:
                batch(1, 1, -1, True)
                batch(8, 0, 0, True)
            else:
                batch(1, 1, 0, True)
            for concurrency in ((8,) if only_long else (1, 4, 8)):
                repeats = 3 if concurrency == 1 else 2
                for repeat in range(1, repeats + 1):
                    for pipeline in ((0, 1) if repeat % 2 else (1, 0)):
                        batch(concurrency, pipeline, repeat)



def run_qsa_comparison():
    ready((PREFILL, DECODE))
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    print(json.dumps({"event": "healthy"}), flush=True)
    room = (time.time_ns() // 1000) * 100
    length = 16384
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=16) as http,
        concurrent.futures.ThreadPoolExecutor(max_workers=8) as clients,
    ):
        def batch(concurrency, repeat, warmup=False):
            nonlocal room
            work = []
            for index in range(concurrency):
                room += 1
                paragraph = PASSAGES[index % len(PASSAGES)]
                prompt = tokenizer.encode(
                    f"Request {index}. " + paragraph * (length // 8 + 1)
                ).ids[:length]
                assert len(prompt) == length
                work.append((prompt, room, {
                    "event": "request", "index": index, "repeat": repeat,
                    "warmup": warmup, "concurrency": concurrency,
                }))
            start = time.perf_counter()
            futures = [clients.submit(run, http, prompt, 10, rid, context)
                       for prompt, rid, context in work]
            results = [future.result() for future in futures]
            elapsed = time.perf_counter() - start
            for result in results:
                print(json.dumps(result), flush=True)
            print(json.dumps({
                "event": "batch", "length": length, "concurrency": concurrency,
                "warmup": warmup, "repeat": repeat, "seconds": elapsed,
                "output_tok_s": 10 * concurrency / elapsed,
            }), flush=True)

        batch(1, 0, True)
        batch(8, 0, True)
        for repeat in (1, 2):
            batch(1, repeat)
            batch(8, repeat)


if __name__ == "__main__":
    if sys.argv[1] == "qsa-long":
        run_qsa_comparison()
    elif sys.argv[1] in ("pipeline", "pipeline-long"):
        run_pipeline_study(sys.argv[1] == "pipeline-long")
    else:
        main()
