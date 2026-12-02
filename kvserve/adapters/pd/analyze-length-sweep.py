"""Pair actual raw and compressed sender logs with exact prompt lengths."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from kv_comm_stats import communication_stats, read_json_lines

LENGTHS=(4096,8192,20480)
ROUTES={"raw":"fp8-qsa-raw","compressed":"mixhq-qsa-frame48"}
OPT_CHECK=re.compile(r"QWEN_GDN_QKL2_CHECK rank=(\d+) length=(\d+) rows=(\d+) .*accepted=(\d) v_exact=(\d) qk_rel_rms_and_max=(\[\[.*?\]\])")
QSA_CHECK=re.compile(r"KV_PREFILL_QSA_MEASURE length=(\d+) rows=(\d+).*?tile=(None|\([^)]*\))")
LATEST_READY=re.compile(r"QWEN_PD_FINAL_READY room=(\d+) host_ns=(\d+)")
DECODE_REG=re.compile(r"QWEN_DECODE_GRAPH_SPLIT")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_route(route,profile):
    label="length-"+route
    rc=Path(label+".status")
    client=Path(f"{profile}-{label}.jsonl")
    prefill=Path(label,f"{profile}-prefill.log")
    decode=Path(label,f"{profile}-decode.log")
    if not client.exists():
        return {"status":rc.read_text().strip() if rc.exists() else None}
    events=read_json_lines(client)
    healthy=[r for r in events if r.get("event")=="healthy"]
    reqs={r["room"]:r for r in events if r.get("event")=="request"}
    prompts={str(r["input_length"]):r["digest"] for r in events if r.get("event")=="prompt_fingerprint"}
    log=prefill.read_text().splitlines() if prefill.exists() else []
    checks=[]
    qsa=[]
    ready={}
    for line in log:
        if check:=OPT_CHECK.search(line):
            rank,length,rows,ok,v_exact,stats=check.groups()
            checks.append(dict(rank=int(rank),length=int(length),rows=int(rows),accepted=int(ok)==1,
                   v_exact=int(v_exact)==1,qk_rel_rms_and_max=json.loads(stats)))
        if check:=QSA_CHECK.search(line):
            length,rows,tile=check.groups()
            qsa.append(dict(length=int(length),rows=int(rows),tile=tile))
        if match:=LATEST_READY.search(line):
            room,when=map(int,match.groups())
            ready[room]=max(when,ready.get(room,0))
    schedule={}
    medians={}
    for length in LENGTHS:
        trial=[x for x in events if x.get("event")=="summary"
               and x["input_length"]==length and not x["warmup"]]
        key=str(length)
        if len(trial)!=3 or not prefill.exists():
            continue
        assert all(row["requests"]==20 and row["concurrency"]==20 and row["output_tokens"]==160 for row in trial)
        records=communication_stats(prefill,client,"length_"+key)["rounds"]
        for timed,stats in zip(trial,records,strict=True):
            study=[reqs[room] for room in timed["rooms"]]
            assert all(r["input_tokens"]==length and r["output_tokens"]==8 for r in study)
            start=min(r["submit_ns"] for r in study)
            stats["last_prefill_ready_ms"]=(max(ready[r["room"]] for r in study)-start)/1e6
            stats["rooms"]=timed["rooms"]
            stats["output_ids"]={r["id"]:r["output_ids"] for r in study}
            components=stats["bytes_by_component"]
            if route=="raw":
                assert not components.get("kvserve_frame") and not components.get("gdn_int4"),components
            else:
                assert components.get("kvserve_frame") and components.get("gdn_int4"),components
        fields=("output_tok_s","jct_s","ttft_p50_ms","ttft_p95_ms","tpot_p50_ms","bytes",
                "rdma_active_ms","last_rdma_ms","last_prefill_ready_ms","last_rdma_to_last_output_ms")
        agg={f:median(r[f] for r in records) for f in fields}
        agg["rates"]=[r["output_tok_s"] for r in records]
        agg["bytes_mib"]=agg["bytes"]/2**20
        medians[key]=agg
        schedule[key]=records
    return dict(status=rc.read_text().strip() if rc.exists() else None,
                optimizer_sha256=healthy[0]["optimizer_sha256"] if healthy else None,
                exact_prompt_fingerprints=prompts,medians=medians,rounds=schedule,
                gdn_fusion_live=checks,qsa_live=qsa,
                split_decode_graph=bool(DECODE_REG.search(decode.read_text())) if decode.exists() else None,
                diagnostics=[line for line in log if any(x in line for x in
                    ("Error","Exception","QWEN_GDN_LAYOUT_CHECK","QWEN_GDN_LAYOUT_OUTPUT_CHECK","KV_PREFILL_QSA_SKIP"))][-35:])


cases={name:summarize_route(name,profile) for name,profile in ROUTES.items()}
raw, comp=cases["raw"],cases["compressed"]
comparison={}
if all(case.get("medians") for case in cases.values()):
    assert raw["optimizer_sha256"]==comp["optimizer_sha256"]
    assert raw["exact_prompt_fingerprints"]==comp["exact_prompt_fingerprints"]
    for n in set(raw["medians"]) & set(comp["medians"]):
        a,b=raw["medians"][n],comp["medians"][n]
        comparison[n]=dict(compression_ratio_raw_over_compressed=a["bytes"]/b["bytes"],
            reduction_pct=(1-b["bytes"]/a["bytes"])*100,
            raw_tok_s=a["output_tok_s"],compressed_tok_s=b["output_tok_s"],
            throughput_change_percent=(b["output_tok_s"]/a["output_tok_s"]-1)*100,
            raw_wire_mib=a["bytes_mib"],compressed_wire_mib=b["bytes_mib"])

paths=("worker.sh","hotpot-client.py","profiling/gdn_backend.py","profiling/gdn_triton.py",
       "profiling/gdn_qkl2.py","profiling/qkl2-plan.json","profiling/gdn_layout.py",
       "prefill-tune/candidate.py","hc-control/mode.json")
print(json.dumps(dict(model="Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp",
    sglang="HYGON SGLang 0.5.18",
    image="sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5",
    cards={"prefill":"f14r2n18 HCU6,7","decode":"f14r2n19 HCU0,1"},
    context_limit=24576,prefill_token_budget=32768,max_concurrency=20,
    output_tokens_per_request=8,exact_input_lengths=LENGTHS,prompt_data_sha256=sha("hotpotqa.jsonl"),
    formulas={"ratio":"median summed raw sender wire bytes / median summed compressed sender wire bytes",
        "throughput":"160 output tokens / wall-clock duration for the batch"},
    measured_accuracy=False,cases=cases,comparison=comparison,
    gdn_qkl2_micro=read_json_lines("profiling/qkl2-micro.jsonl"),
    qkl2_plan=json.loads(Path("profiling/qkl2-plan.json").read_text()),
    code_sha256={p:sha(p) for p in paths},
    remote_directory=str(Path.cwd())),indent=2))
