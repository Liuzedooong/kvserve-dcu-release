#!/usr/bin/env python3
"""Compare matched native and INT4 real Mooncake Store replay results."""
import argparse
import json
import math
from pathlib import Path


def load(path): return json.loads(path.read_text())


def quantile(values, q):
    v=sorted(values); i=(len(v)-1)*q; a,b=math.floor(i),math.ceil(i)
    return v[a] if a==b else v[a]*(b-i)+v[b]*(i-a)


def read(arm, path, mode):
    cfg=load(arm/"config.json"); summary=load(arm/"summary.json")
    rows=[json.loads(x) for x in (arm/"requests.jsonl").read_text().splitlines()]
    events=load(path)
    if cfg["mode"] != mode or summary["status"] != "complete": raise ValueError("bad arm")
    if [r["request_id"] for r in rows] != cfg["request_ids"]: raise ValueError("replay order mismatch")
    if [r["request_id"] for r in events["requests"]] != cfg["request_ids"]: raise ValueError("event order mismatch")
    return cfg, rows, events


def stats(rows, events, discard_measured=0):
    pairs=[(r,e) for r,e in zip(rows,events) if r["phase"] == "measured"]
    pairs=pairs[discard_measured:]
    if not pairs: raise ValueError("no measured requests")
    wall=(pairs[-1][0]["end_monotonic_ns"]-pairs[0][0]["send_monotonic_ns"])/1e9
    if wall <= 0: raise ValueError("invalid measured wall time")
    ttft=[r["first_token_ttft_s"] for r,_ in pairs]; jct=[r["e2e_s"] for r,_ in pairs]
    if any(v is None for v in ttft+jct): raise ValueError("missing latency")
    sums=("forward_prompt_tokens","historical_prefix_forward_tokens","store_restored_tokens",
          "store_get_payload_bytes","store_get_underlying_ms","store_restore_ms",
          "store_put_payload_bytes","store_put_underlying_ms","store_encode_gather_ms")
    return dict(measured_requests=len(pairs), measured_wall_s=wall,
                throughput_requests_per_s=len(pairs)/wall,
                ttft_p50_s=quantile(ttft,.5),ttft_p95_s=quantile(ttft,.95),
                jct_p50_s=quantile(jct,.5),jct_p95_s=quantile(jct,.95),
                **{name:sum(e[name] for _,e in pairs) for name in sums})


def main():
    p=argparse.ArgumentParser(); p.add_argument("raw",type=Path); p.add_argument("int4",type=Path)
    p.add_argument("--raw-events",type=Path,required=True); p.add_argument("--int4-events",type=Path,required=True)
    p.add_argument("--discard-measured",type=int,default=0,
                   help="exclude this many initial measured requests from summaries, retain all paired rows")
    p.add_argument("--max-workspace-delta-bytes",type=int,default=0,
                   help="allow at most this absolute difference in GPU workspace bytes")
    p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    if a.out.exists(): p.error("output exists")
    if a.discard_measured < 0 or a.max_workspace_delta_bytes < 0:
        p.error("discard count and workspace delta must be nonnegative")
    rc,rr,re=read(a.raw,a.raw_events,"raw"); ic,ir,ie=read(a.int4,a.int4_events,"compressed")
    match=("trace_sha256","request_ids","model","physical_kv_bytes_declared","schedule","gap_scale","salt","seed","sampling")
    if any(rc[k] != ic[k] for k in match): raise ValueError("unmatched workload configuration")
    if re["bound"]["wire_format"] != "raw" or ie["bound"]["wire_format"] != "int4": raise ValueError("bad Store format")
    if re["provider"]["expected_endpoint"] != ie["provider"]["expected_endpoint"]: raise ValueError("different Store providers")
    for key in ("active_bf16_bytes","raw_object_bytes","block_tokens"):
        if re["bound"][key] != ie["bound"][key]: raise ValueError(f"unmatched GPU allocation component {key}")
    workspace_delta = ie["bound"]["workspace_bytes"] - re["bound"]["workspace_bytes"]
    if abs(workspace_delta) > a.max_workspace_delta_bytes:
        raise ValueError("GPU workspace difference exceeds the allowed byte count")
    paired=[]
    measured_index=0
    for r,i,x,y in zip(rr,ir,re["requests"],ie["requests"]):
        if (r["prompt_sha256"],r["max_tokens"]) != (i["prompt_sha256"],i["max_tokens"]): raise ValueError("prompt mismatch")
        if not (r["phase"] == i["phase"] == x["phase"] == y["phase"]): raise ValueError("request phase mismatch")
        included = r["phase"] == "measured" and measured_index >= a.discard_measured
        if r["phase"] == "measured": measured_index += 1
        paired.append(dict(request_id=r["request_id"],phase=r["phase"],
            included_in_summary=included,
            raw_ttft_s=r["first_token_ttft_s"],int4_ttft_s=i["first_token_ttft_s"],
            raw_jct_s=r["e2e_s"],int4_jct_s=i["e2e_s"],
            raw_store_tokens=x["store_restored_tokens"],int4_store_tokens=y["store_restored_tokens"],
            raw_store_bytes=x["store_get_payload_bytes"],int4_store_bytes=y["store_get_payload_bytes"],
            raw_get_ms=x["store_get_underlying_ms"],int4_get_ms=y["store_get_underlying_ms"],
            raw_forward_prompt_tokens=x["forward_prompt_tokens"],int4_forward_prompt_tokens=y["forward_prompt_tokens"],
            first_token_equal=r["output_token_ids"][:1] == i["output_token_ids"][:1],
            all_output_tokens_equal=r["output_token_ids"] == i["output_token_ids"]))
    measured=[x for x in paired if x["included_in_summary"]]
    if not measured: raise ValueError("discard excludes every measured request")
    result=dict(raw=stats(rr,re["requests"],a.discard_measured),
      int4=stats(ir,ie["requests"],a.discard_measured),
      discarded_initial_measured_requests=a.discard_measured,
      raw_bound=re["bound"],int4_bound=ie["bound"],provider=re["provider"]["expected_endpoint"],
      gpu_workspace_int4_minus_raw_bytes=workspace_delta,
      diagnostics_enabled=bool(re["proof_required"] or ie["proof_required"]),
      first_token_equal=sum(x["first_token_equal"] for x in measured),
      all_output_tokens_equal=sum(x["all_output_tokens_equal"] for x in measured),paired_requests=paired,
      caveats=["CPU diagnostic smoke changes request latency; do not use for timing",
               "logical payload bytes are not physical network bytes",
               "both arms use controlled object batches; raw passes native GPU vectors",
               "continuation equality is not task accuracy"])
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="paired_requests"},indent=2))


if __name__=="__main__": main()
