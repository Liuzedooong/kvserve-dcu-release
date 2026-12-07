"""Paired vLLM P/D measurements with real Mooncake send/restore evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid


def remote(host, *command, **options):
    return subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
         host, shlex.join(map(str, command))], capture_output=True, text=True, **options
    )


def http(url, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    return build_opener(ProxyHandler({})).open(request, timeout=timeout)


def wait_ready(url):
    for _ in range(100):
        try:
            with http(url + "/health", timeout=3):
                return
        except (URLError, TimeoutError):
            time.sleep(3)
    raise RuntimeError(f"vLLM endpoint did not become healthy: {url}")


def request_pair(prefill, decode, bootstrap, engine, rank, repeats):
    transfer = "kvserve-pd-" + uuid.uuid4().hex
    city, country = (("Paris", "France"), ("Oslo", "Norway"), ("Rome", "Italy"))[rank % 3]
    prompt = (f"{city} is in {country}. " * repeats
              + f"Question: What country is {city} in? Answer:")
    body = dict(model="qwen3-8b", prompt=prompt, temperature=0, max_tokens=4,
                return_token_ids=True, ignore_eos=True, cache_salt=transfer,
                request_id=transfer)
    producer = dict(body, max_tokens=1, kv_transfer_params={
        "transfer_id": transfer, "do_remote_decode": True, "do_remote_prefill": False})
    consumer = dict(body, stream=True, stream_options={"include_usage": True},
                    kv_transfer_params={"transfer_id": transfer, "do_remote_decode": False,
                                        "do_remote_prefill": True, "remote_bootstrap_addr": bootstrap,
                                        "remote_engine_id": engine})

    def prime():
        with http(prefill + "/v1/completions", producer) as response:
            return json.load(response)["usage"]["prompt_tokens"]

    count = 0
    ttft = output_usage = None
    done = False
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as worker:
        sent = worker.submit(prime)
        with http(decode + "/v1/completions", consumer) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                output_usage = event.get("usage") or output_usage
                for choice in event.get("choices", []):
                    tokens = choice.get("token_ids") or []
                    if tokens and ttft is None:
                        ttft = time.monotonic() - start
                    count += len(tokens)
        prefill_tokens = sent.result()
    if not done or count != 4 or ttft is None or not output_usage:
        raise RuntimeError(f"Incomplete decode stream for {transfer}")
    if output_usage["prompt_tokens"] != prefill_tokens:
        raise RuntimeError(f"Prefill and decode input lengths differ for {transfer}")
    return {"rank": rank, "prompt_tokens": prefill_tokens, "output_tokens": count,
            "transfer_id": transfer, "ttft_s": ttft, "e2e_s": time.monotonic() - start}


def check_transfers(arm, rows, prefill, decode):
    if re.search(r"KVServe P/D send failed|MooncakeXferMetadata transfer failed", prefill + decode):
        raise RuntimeError(f"{arm}: Mooncake transfer error")
    keys = {row["transfer_id"] for row in rows}
    if arm == "raw":
        if "KVServe P/D compression active" in prefill + decode:
            raise RuntimeError("Raw arm enabled compression")
        records = re.findall(r"KVServe P/D raw bytes=(\d+) transfers=([a-z0-9,-]+)", prefill)
        seen = {key for _, transfers in records for key in transfers.split(",")}
        if not keys <= seen:
            raise RuntimeError("Raw arm lacks transport evidence")
        return sum(int(size) for size, _ in records)
    profile = r"KVServe P/D compression active: (dcu-hadamard-mixhq4-bitpack4-v1-[a-f0-9]+) pages="
    p_profile, d_profile = re.search(profile, prefill), re.search(profile, decode)
    if not p_profile or not d_profile or p_profile[1] != d_profile[1]:
        raise RuntimeError("MixHQ profile mismatched between prefill and decode")
    total = 0
    for key in keys:
        sent = re.findall(rf"KVServe P/D send req=\S*{key}\S* pages=(\d+) bytes=(\d+) raw_bytes=(\d+)", prefill)
        restored = re.findall(rf"KVServe P/D restored req=\S*{key}\S* pages=(\d+)", decode)
        if len(sent) != 1 or len(restored) != 1:
            raise RuntimeError(f"Missing or duplicate compressed send/restore for {key}")
        pages, wire, raw = map(int, sent[0])
        if pages != int(restored[0]) or pages <= 0 or not 0 < wire < raw:
            raise RuntimeError(f"Invalid compressed transfer for {key}")
        total += wire
    return total


def run_arm(root, args, role_hosts, arm, folder):
    folder.mkdir()
    run_id = uuid.uuid4().hex[:16]
    logs = {}
    try:
        for role, host, gpu in role_hosts:
            result = remote(host, "env", f"KVSERVE_MODEL_DIR={args.model_dir}", "bash",
                            root / "launch_pd.sh", args.workdir, role, arm, run_id,
                            gpu, args.concurrency)
            if result.returncode:
                raise RuntimeError(f"{role} failed to launch: {result.stderr.strip()}")
        prefill = f"http://{args.prefill_host}:18660"
        decode = f"http://{args.decode_host}:18661"
        bootstrap = f"http://{args.prefill_host}:19660"
        wait_ready(prefill)
        wait_ready(decode)
        with http(bootstrap + "/query") as response:
            engine = json.load(response)["0"]["engine_id"]
        rows = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for wave in range(args.rounds + 1):
                if wave == 1:
                    start = time.monotonic()
                lengths = (64, 144, 256)
                jobs = [pool.submit(request_pair, prefill, decode, bootstrap, engine, rank,
                                    lengths[(wave + rank) % len(lengths)])
                        for rank in range(args.concurrency)]
                rows.extend(job.result() for job in jobs)
            wall = time.monotonic() - start
    finally:
        for role, host, _ in role_hosts:
            name = f"kvserve-vllm-pd-{run_id}-{role}"
            result = remote(host, "bash", "-c",
                            'label=$(docker inspect -f \'{{index .Config.Labels "org.kvserve.vllm-run"}}\' "$1" 2>/dev/null); '
                            'if [[ "$label" == "$2" ]]; then docker logs "$1"; docker rm -f "$1" >/dev/null; fi',
                            "cleanup", name, run_id)
            logs[role] = result.stdout + result.stderr
            (folder / f"{role}.log").write_text(logs[role])
    wire = check_transfers(arm, rows, logs["prefill"], logs["decode"])
    measured = rows[args.concurrency:]
    ttfts = [r["ttft_s"] for r in measured]
    (folder / "requests.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {"group": arm, "measured_requests": len(measured), "wall_s": wall,
               "output_throughput_tokens_per_s": sum(r["output_tokens"] for r in measured) / wall,
               "ttft_p50_s": statistics.median(ttfts),
               "ttft_p95_s": statistics.quantiles(ttfts, n=100, method="inclusive")[94],
               "wire_bytes_including_warmup": wire}
    return [r["prompt_tokens"] for r in rows], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--prefill-host", default=os.environ.get("KVSERVE_PD_PREFILL_HOST"))
    parser.add_argument("--decode-host", default=os.environ.get("KVSERVE_PD_DECODE_HOST"))
    parser.add_argument("--prefill-gpu", type=int, default=int(os.environ.get("KVSERVE_PD_PREFILL_GPU", "0")))
    parser.add_argument("--decode-gpu", type=int, default=int(os.environ.get("KVSERVE_PD_DECODE_GPU", "0")))
    parser.add_argument("--model-dir", default=os.environ.get("KVSERVE_MODEL_DIR", "/public/share/rogon_admin/models/Qwen3-8B"))
    parser.add_argument("--concurrency", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rounds", type=int, choices=range(2, 5), default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    hosts = (args.prefill_host, args.decode_host)
    if (any(not host or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.\-]*", host) for host in hosts)
            or hosts[0] == hosts[1]):
        parser.error("provide two different allocated compute node hostnames")
    if not re.fullmatch("[a-z0-9-]+", args.tag) or min(args.prefill_gpu, args.decode_gpu) < 0:
        parser.error("use a lowercase tag and nonnegative GPU indices")
    if not (args.workdir / "store/pd/kvserve_mooncake_connector.py").is_file():
        parser.error("prepare the work directory again to install the P/D connector")
    role_hosts = [("prefill", hosts[0], args.prefill_gpu), ("decode", hosts[1], args.decode_gpu)]
    root = Path(__file__).resolve().parent
    plan = {"scenario": "pd", "roles": role_hosts, "groups": ["raw", "kvserve"],
            "concurrency": args.concurrency, "warmup_rounds": 1, "measured_rounds": args.rounds}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    folder = args.workdir / f"pd-{args.tag}"
    folder.mkdir()
    (folder / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    raw_inputs, raw = run_arm(root, args, role_hosts, "raw", folder / "raw")
    compressed_inputs, compressed = run_arm(root, args, role_hosts, "kvserve", folder / "kvserve")
    if raw_inputs != compressed_inputs:
        raise RuntimeError("Raw and KVServe inputs differ")
    result = dict(plan, raw=raw, kvserve=compressed,
                  throughput_speedup=compressed["output_throughput_tokens_per_s"] / raw["output_throughput_tokens_per_s"],
                  ttft_p50_speedup=raw["ttft_p50_s"] / compressed["ttft_p50_s"])
    (folder / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
