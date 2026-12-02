import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from threading import Lock
import time

from jinja2 import Environment
from tokenizers import Tokenizer

from client_qwen import DECODE, PREFILL, generate, ready, stream, request as api_request

ROOT = Path("/capture")
LENGTHS = tuple(map(int, os.environ.get("QWEN_TUNE_LENGTHS", "16384").split(",")))
OUTPUT = int(os.environ.get("KVSERVE_PD_OUTPUT", "8"))
CONCURRENCY = int(os.environ.get("KVSERVE_PD_CONCURRENCY", "20"))
REQUESTS = int(os.environ.get("KVSERVE_PD_REQUESTS", "20"))
ROUNDS = int(os.environ.get("KVSERVE_PD_ROUNDS", "3"))
LOG_LOCK = Lock()
PHASE = "startup"
USER_SECTION = re.compile(
    r"<\|start_header_id\|>user<\|end_header_id\|>\n\n(.*)"
    r"<\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\n\n",
    re.DOTALL,
)
QUESTION = re.compile(r"(?im)^\s*question\s*:")


def log(**data):
    with LOG_LOCK:
        print(json.dumps(dict(phase=PHASE, **data), ensure_ascii=False), flush=True)


def prompts():
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    template = Environment().from_string(Path("/model/chat_template.jinja").read_text())
    data = {length: [] for length in LENGTHS}
    marker = "QWEN_HOTPOT_CONTEXT_SPLIT_MARKER"
    for line in (ROOT / "hotpotqa.jsonl").read_text().splitlines():
        row = json.loads(line)
        user = USER_SECTION.search(row["prompt"]).group(1)
        question = list(QUESTION.finditer(user))
        split = question[-1].start() if question else user.rfind("\n")
        if split < 0:
            raise ValueError(f"Missing question in row {row['id']}")
        rendered = template.render(
            messages=[{"role": "user", "content": marker + user[split:]}],
            add_generation_prompt=True, enable_thinking=False,
        )
        prefix, suffix = rendered.split(marker)
        first, context, last = [
            tokenizer.encode(text, add_special_tokens=False).ids
            for text in (prefix, user[:split], suffix)
        ]
        for length in LENGTHS:
            target = length - len(first) - len(last)
            if target <= 0 or not context:
                raise ValueError(f"Invalid prompt geometry for row {row['id']}")
            ids = first + (context * math.ceil(target / len(context)))[:target] + last
            assert len(ids) == length
            data[length].append((row["id"], ids))
    assert all(len(items) == 20 for items in data.values())
    return data


def request(pool, item, room, warmup):
    row_id, ids = item
    payload = {
        "input_ids": ids,
        "bootstrap_host": "12.6.14.38",
        "bootstrap_port": 40204,
        "bootstrap_room": room,
        "sampling_params": {"temperature": 0, "max_new_tokens": OUTPUT, "ignore_eos": True},
    }
    start = time.perf_counter_ns()
    p = pool.submit(generate, PREFILL, payload)
    d = pool.submit(stream, payload)
    result, first, last, count = d.result()
    prefill = p.result()
    elapsed = time.perf_counter_ns() - start
    meta = result["meta_info"]
    if (count != OUTPUT or len(result.get("output_ids", [])) != count
            or meta.get("prompt_tokens") != len(ids) or "error" in prefill):
        raise RuntimeError((row_id, room, prefill, result))
    entry = dict(event="request", warmup=warmup, id=row_id, room=room,
                 input_tokens=len(ids), output_tokens=count, client_token_times=result["client_token_times"], ttft_ms=(first - start) / 1e6,
                 submit_ns=start, first_ns=first, last_ns=last,
                 output_ids=result["output_ids"], tpot_ms=(last - first) / (count - 1) / 1e6 if count>1 else 0.0,
                 prefill_meta=prefill.get("meta_info",{}),decode_meta=meta,
                 request_ms=elapsed / 1e6, spec_verify_ct=meta.get("spec_verify_ct", 0),
                 spec_accept_length=meta.get("spec_accept_length", 0),
                 spec_accept_rate=meta.get("spec_accept_rate", 0))
    log(**entry)
    return entry


def main():
    global PHASE
    data={length:items[:REQUESTS] for length,items in prompts().items()}
    assert set(data)==set(LENGTHS), list(data)
    config=(ROOT/"hc-control/mode.json").read_bytes()
    plan=(ROOT/"profiling/qkl2-plan.json").read_bytes()
    ready((PREFILL,DECODE),timeout=780)
    log(event="healthy",lengths=LENGTHS,profile=os.environ["QWEN_BENCH_PROFILE"],
        optimizer_sha256=hashlib.sha256(config+plan).hexdigest())
    for length,prompts_at_length in data.items():
        raw=json.dumps(prompts_at_length,separators=(",",":"),ensure_ascii=False).encode()
        log(event="prompt_fingerprint",input_length=length,
            digest=hashlib.sha256(raw).hexdigest(),requests=len(prompts_at_length))
    stride=1<<22
    room_base=(time.time_ns()//10000*4096)//stride*stride
    idx=0

    def batch(length,warmup=False):
        global PHASE
        nonlocal idx
        PHASE=f"length_{length}"
        idx+=1
        items=data[length]
        started=time.perf_counter()
        with (concurrent.futures.ThreadPoolExecutor(max_workers=2*CONCURRENCY) as http,
              concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as clients):
            jobs=[clients.submit(request,http,item,room_base+idx*stride+i*2048+382,warmup)
                  for i,item in enumerate(items,1)]
            rows=[job.result() for job in jobs]
        elapsed=time.perf_counter()-started
        assert len(rows)==REQUESTS and all(r["input_tokens"]==length and r["output_tokens"]==OUTPUT for r in rows)
        ttft=sorted(row["ttft_ms"] for row in rows)
        log(event="summary",index=idx,profile=os.environ["QWEN_BENCH_PROFILE"],
            input_length=length,paced=False,warmup=warmup,concurrency=CONCURRENCY,
            rooms=[r["room"] for r in rows],requests=len(rows),output_tokens=len(rows)*OUTPUT,
            jct_s=elapsed,input_tokens=len(rows)*length,input_tok_s=len(rows)*length/elapsed,output_tok_s=len(rows)*OUTPUT/elapsed,ttft_p50_ms=statistics.median(ttft),
            ttft_p95_ms=ttft[math.ceil(.95*len(ttft))-1],
            tpot_p50_ms=statistics.median(r["tpot_ms"] for r in rows))

    for length in LENGTHS:
        batch(length,warmup=True)
    for order in [LENGTHS[i%len(LENGTHS):]+LENGTHS[:i%len(LENGTHS)] for i in range(ROUNDS)]:
        for length in order:
            batch(length)


if __name__ == "__main__":
    main()
