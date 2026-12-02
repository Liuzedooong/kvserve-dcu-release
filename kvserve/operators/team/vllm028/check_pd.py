"""Compare an actual Mooncake P/D request with local BF16 inference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
import uuid


def rpc(url, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


prefill, decode, bootstrap, output = sys.argv[1:]
engine = rpc(bootstrap + "/query")["0"]["engine_id"]
rows = []
for length, city, country in [(64, "Paris", "France"), (144, "Oslo", "Norway"), (256, "Rome", "Italy")]:
    tag = "kvserve-pd-" + uuid.uuid4().hex[:10]
    chat = f"{city} is in {country}. " * length + f"Question: What country is {city} in? Answer:"
    body = {"model": "qwen3-8b", "prompt": chat, "temperature": 0, "max_tokens": 4,
            "return_token_ids": True, "ignore_eos": True, "cache_salt": tag,
            "request_id": tag}
    p = dict(body, max_tokens=1, kv_transfer_params={
        "transfer_id": tag, "do_remote_decode": True, "do_remote_prefill": False})
    d = dict(body, kv_transfer_params={
        "transfer_id": tag, "do_remote_decode": False, "do_remote_prefill": True,
        "remote_bootstrap_addr": bootstrap, "remote_engine_id": engine})
    begin = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as threads:
        prepared = threads.submit(rpc, prefill + "/v1/completions", p)
        result = rpc(decode + "/v1/completions", d)
        pr = prepared.result()
    took = time.monotonic() - begin
    raw = rpc(decode + "/v1/completions",
              dict(body, cache_salt=tag+"-raw", request_id=tag+"-raw"))
    a, b = result["choices"][0], raw["choices"][0]
    assert pr["usage"]["prompt_tokens"] == result["usage"]["prompt_tokens"] >= 256
    rows.append({"request_id": tag, "prompt_tokens": result["usage"]["prompt_tokens"],
                 "pd_s": took, "pd_text": a["text"], "raw_text": b["text"],
                 "pd_token_ids": a.get("token_ids"), "raw_token_ids": b.get("token_ids"),
                 "expected_answer_present": country.lower() in a["text"].lower(),
                 "same_output": a["text"] == b["text"]})
    print(json.dumps(rows[-1]), flush=True)
    Path(output).write_text(json.dumps(rows, indent=2) + "\n")
assert all(row["expected_answer_present"] for row in rows)
