from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

PATTERN = re.compile(
    r"KVCOMM_RDMA room=(-?\d+) rank=(\d+) kind=(\S+) bytes=(\d+) paced=(\d+) "
    r"queued_ns=(\d+) service_begin_ns=(\d+) service_end_ns=(\d+) "
    r"start_ns=(\d+) end_ns=(\d+) status=(-?\d+)"
)
FINAL = re.compile(r"QWEN_PD_FINAL_DONE room=(\d+) host_ns=(\d+)")


def union_ns(intervals):
    current = 0
    total = 0
    for start, end in sorted(intervals):
        if end > current:
            total += end - max(start, current)
            current = end
    return total


def read_json_lines(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.startswith("{") and line.endswith("\n")]


def communication_stats(server, client, phase):
    rows = read_json_lines(client)
    requests = {r["room"]: r for r in rows if r["event"] == "request"}
    rounds = [r for r in rows if r["event"] == "summary" and r["phase"] == phase and not r["warmup"]]
    assert len(rounds) == 3, (phase, len(rounds))
    wire = []
    final = {}
    with Path(server).open() as f:
        for line in f:
            if m := PATTERN.search(line):
                room, rank, kind, count, paced, queued, service_begin, service_end, start, end, rc = m.groups()
                wire.append((int(room),int(rank),kind,int(count),int(paced),int(queued),
                             int(service_begin),int(service_end),int(start),int(end),int(rc)))
            if m := FINAL.search(line):
                room, t = map(int,m.groups())
                final[room] = max(final.get(room, 0), t)
    data = []
    for r in rounds:
        rooms = set(r["rooms"])
        tasks = [requests[room] for room in rooms]
        assert len(tasks) == r["requests"] == 20 and r["output_tokens"] == 160
        assert all(x["input_tokens"] == r["input_length"] and x["output_tokens"] == 8 for x in tasks)
        first = min(x["submit_ns"] for x in tasks)
        last = max(x["last_ns"] for x in tasks)
        window_end = first + int(r["jct_s"]*1e9)
        tracked = [w for w in wire if w[0] in rooms or (w[0] == -1 and first <= w[8] <= window_end)]
        assert rooms == {w[0] for w in tracked if w[0]>=0}
        assert {w[1] for w in tracked} == {0,1}
        assert all(w[10]==0 for w in tracked)
        expected_paced = phase.startswith("paced")
        assert all(bool(w[4]) == expected_paced for w in tracked if w[0]>=0)
        packets = [(w[8], w[9]) for w in tracked]
        modeled = [(w[6],w[7]) for w in tracked if w[4]]
        rdma_ns = union_ns(packets)
        service_ns = union_ns(packets + modeled)
        depths = Counter()
        component_intervals = {}
        rank_bytes = Counter()
        raw_4k_sizes = {
            57729024: "gdn_raw_state", 184336: "qwen_ple",
            12384: "qwen_qsa_ring", 3145728: "qwen_qsa_pages", 1600: "aux_metadata",
        } if str(client.name).startswith("fp8-qsa-raw-") and r["input_length"]==4096 else {}
        for w in tracked:
            k = raw_4k_sizes.get(w[3], w[2]) if w[2] == "other" else w[2]
            depths[k] += w[3]
            component_intervals.setdefault(k, []).append((w[8], w[9]))
            rank_bytes[w[1]] += w[3]
        last_wr = max(w[9] for w in tracked)
        gate_times=[(requests[room]["first_ns"] - max(w[9] for w in tracked if w[0]==room))/1e6
                    for room in rooms]
        finalized = [final[r] for r in rooms if r in final]
        before_send=(min(w[5] for w in tracked)-first)/1e6
        data.append({
            "jct_s": r["jct_s"],"output_tok_s": r["output_tok_s"],
            "ttft_p50_ms": r["ttft_p50_ms"], "ttft_p95_ms": r["ttft_p95_ms"],
            "tpot_p50_ms": r["tpot_p50_ms"],
            "rdma_active_ms": rdma_ns/1e6,"rdma_fraction": rdma_ns/(r["jct_s"]*1e9),
            "rdma_plus_modeled_link_ms": service_ns/1e6,
            "rdma_plus_modeled_link_fraction": service_ns/(r["jct_s"]*1e9),
            "before_first_transfer_queued_ms": before_send,
            "last_rdma_ms": (last_wr-first)/1e6,
            "last_sender_done_ms": (max(finalized)-first)/1e6 if len(finalized)==20 else None,
            "last_rdma_to_last_output_ms": (last-last_wr)/1e6,
            "last_rdma_to_request_first_token_p50_ms": median(gate_times),
            "bytes": sum(depths.values()),"bytes_by_component": dict(depths),
            "rdma_active_ms_by_component": {k:union_ns(v)/1e6 for k,v in component_intervals.items()},
            "bytes_per_rank": dict(rank_bytes),
            "unattributed_bytes": sum(w[3] for w in tracked if w[0]==-1),
            "paced_bytes": sum(w[3] for w in tracked if w[4]),
            "rdma_calls": len(tracked),
        })
    keys=[k for k in data[0] if all(isinstance(x[k],(int,float)) for x in data)]
    return {"rounds": data,"medians": {k:median(x[k] for x in data) for k in keys}}
