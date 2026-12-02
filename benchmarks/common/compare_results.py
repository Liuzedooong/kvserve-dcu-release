"""Aggregate actual paired evidence, never substitute a historical RAW reference."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime as rt


def union_seconds(intervals):
    end = 0
    total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop-max(start, end))
        end = max(end, stop)
    return total/1e9


def public_group(c):
    return rt.normalize_arm(c.get('test_group', c['arm']))


def storage(c):
    w = Path(c['workdir'])
    s = rt.read(w/('run-'+c['tag'])/'summary.json')
    qs = [json.loads(v) for v in (w/('run-'+c['tag'])/'requests.jsonl').read_text().splitlines()]
    qs = [q for q in qs if q['turn'] > 0]
    assert len(qs) == c['rounds']*c['concurrency'] == s['count']
    assert all(q['input_tokens'] == c['length']+500 and q['output_tokens'] == 16 for q in qs)
    assert {q['turn'] for q in qs} == set(range(1, c['rounds']+1))
    ev = w/('evidence-zedong-q38-lcfull-'+c['tag'])
    tp = c.get('store_tp',4)
    by_rank = [[json.loads(v) for v in (ev/f'rank{rank}.jsonl').read_text().splitlines() if v.strip()] for rank in range(tp)]
    events = [v for rr in by_rank for v in rr]
    reads = [v for v in events if v['event'] in ('native_l3_read', 'cpu_cache_read') and s['wall_start_ns'] <= v['start_ns'] < s['wall_end_ns']]
    if c['scene'] == 'ssd_l3':
        assert reads and all(v['objects'] == v['disk_only_keys'] for v in reads)
    q = rt.read(w/'QUALIFICATION.json')
    row = dict(scene=c['scene'], arm=public_group(c), test_group=public_group(c),
        concurrency=c['concurrency'], requests=len(qs),
        input_token_s=s['continuous_input_tokens_per_s'],
        fresh_input_token_s=500*len(qs)/s['experiment_wall_s'],
        output_token_s=s['continuous_output_tokens_per_s'],
        tp=tp, history_tokens=c['length'], ttft_mean_s=s['ttft_mean_s'], ttft_p50_s=s['ttft_p50_s'], ttft_p95_s=s['ttft_p95_s'],
        tpot_mean_ms=s['tpot_mean_s']*1000, full_wall_s=s['experiment_wall_s'],
        read_or_send_api_s=union_seconds([(v['start_ns'], v['end_ns']) for v in reads]),
        read_or_send_scope=f'Union across {tp} ranks and all formal waves; native GET/H2D API activity, not pure SSD hardware time',
        cached_historical_tokens=sum(min(c['length'], v['actual_cached_tokens']) for v in qs),
        historical_recomputation_source='client cache counts; LC also verifies actual model-forward traces',
        graph_requested=c['graph_requested'], actual_graph=q.get('graph_observed'),
        qualification_passed=q['passed'], input_recipe_sha256=s['recipe_sha256'],
        read_payload_bytes=sum(v['payload_bytes'] for v in reads), evidence=str(w), accuracy_verified=False)
    row['recomputed_historical_tokens'] = c['length']*len(qs)-row['cached_historical_tokens']
    if c['scene']=='hbm_cpu_offload':
        row.update(cpu_reads_by_rank=[sum(v['event']=='cpu_cache_read' and s['wall_start_ns']<=v['start_ns']<s['wall_end_ns'] for v in rr) for rr in by_rank],
                   cpu_peak_bytes_by_rank=[max((v.get('resident_bytes',0) for v in rr if v['event']=='cpu_cache_put'),default=0) for rr in by_rank])
    if public_group(c) == 'kvserve':
        actual = rt.read(w/'RESULT.json')
        row['actual_graph'] = actual['actual_graph_by_rank']
        row['recomputed_historical_tokens'] = actual['historical_recomputed_tokens']
        row['actual_new_forward_tokens'] = actual['actual_new_forward_tokens']
        assert actual['actual_new_forward_tokens'] == 500*len(qs)
    return row


def pd(c):
    w = Path(c['workdir'])
    result = rt.read(w/'RESULT.json')
    rows = [json.loads(v) for v in (w/'client.log').read_text().splitlines() if v.startswith('{')]
    qs = [v for v in rows if v.get('event') == 'request' and not v.get('warmup')]
    assert len(qs) == c['rounds']*c['concurrency']
    assert all(q['input_tokens'] == c['length'] and q['output_tokens'] == 4 for q in qs)
    recipe = [(q['round'], q['index'], q['input_sha256']) for q in qs]
    tokens = [q['output_ids'] for q in sorted(qs, key=lambda q: (q['round'], q['index']))]
    return dict(scene='pd', arm=public_group(c), test_group=public_group(c),
        concurrency=c['concurrency'], requests=len(qs),
        input_token_s=sum(q['input_tokens'] for q in qs)/result['complete_measured_window_s'],
        fresh_input_token_s=128*len(qs)/result['complete_measured_window_s'],
        output_token_s=result['full_window_output_token_s'],
        ttft_mean_s=statistics.mean(q['ttft_ms'] for q in qs)/1000,
        ttft_p50_s=result['client_ttft_p50_s'], ttft_p95_s=result['client_ttft_p95_s'], output_sequences=tokens, tpot_mean_ms=result['client_tpot_mean_s']*1000,
        full_wall_s=result['complete_measured_window_s'],
        read_or_send_api_s=result['rdma_api_activity_union_s'],
        read_or_send_scope='Sender native transfer API activity union over all P/D ranks and all formal waves; not pure IB hardware time',
        cached_historical_tokens=result['historical_cached_tokens'],
        recomputed_historical_tokens=result['historical_recomputed_tokens'],
        graph_requested=c['graph_requested'],
        actual_graph=result.get('actual_graph', result.get('graph_network_evidence')),
        qualification_passed=rt.read(w/'QUALIFICATION.json')['passed'],
        input_recipe_sha256=hashlib.sha256(json.dumps(sorted(recipe), separators=(',', ':')).encode()).hexdigest(),
        transmitted_payload_bytes=result['transmitted_payload_bytes'], evidence=str(w), accuracy_verified=False)


def aggregate(work):
    work = Path(work)
    plan = rt.read(work/'PLAN.json')
    rows = []
    for c in plan['cases']:
        w = Path(c['workdir'])
        assert rt.read(w/'RUN_EXIT.json')['success'], str(w)
        row = pd(c) if c['scene'] == 'pd' else storage(c)
        assert row['qualification_passed']
        rows.append(row)
    comparisons = []
    for scene, concurrency in sorted({(r['scene'], r['concurrency']) for r in rows}):
        pair = [r for r in rows if r['scene'] == scene and r['concurrency'] == concurrency]
        assert len(pair) == 2 and {r['arm'] for r in pair} == {'raw', 'kvserve'}
        raw = next(r for r in pair if r['arm'] == 'raw')
        lc = next(r for r in pair if r['arm'] == 'kvserve')
        assert raw['requests'] == lc['requests'] and raw['graph_requested'] == lc['graph_requested']
        assert raw['input_recipe_sha256'] == lc['input_recipe_sha256']
        rr, lr = raw['read_or_send_api_s'], lc['read_or_send_api_s']
        first_token_agreement = full_output_agreement = None
        if scene == 'pd':
            paired = list(zip(raw.pop('output_sequences'), lc.pop('output_sequences'), strict=True))
            first_token_agreement = sum(a[0] == b[0] for a, b in paired) / len(paired)
            full_output_agreement = sum(a == b for a, b in paired) / len(paired)
        comparisons.append(dict(scene=raw['scene'], concurrency=concurrency,
            raw_input_token_s=raw['input_token_s'], kvserve_input_token_s=lc['input_token_s'],
            raw_output_token_s=raw['output_token_s'], kvserve_output_token_s=lc['output_token_s'],
            output_speedup=lc['output_token_s']/raw['output_token_s'],
            raw_ttft_p95_s=raw.get('ttft_p95_s'), kvserve_ttft_p95_s=lc.get('ttft_p95_s'),
            first_token_agreement=first_token_agreement, full_output_agreement=full_output_agreement,
            raw_ttft_mean_s=raw['ttft_mean_s'], kvserve_ttft_mean_s=lc['ttft_mean_s'],
            raw_ttft_p50_s=raw['ttft_p50_s'], kvserve_ttft_p50_s=lc['ttft_p50_s'],
            raw_tpot_mean_ms=raw['tpot_mean_ms'], kvserve_tpot_mean_ms=lc['tpot_mean_ms'],
            raw_api_s=rr, kvserve_api_s=lr, api_saved_s=rr-lr,
            api_speedup=rr/lr if rr > 0 and lr > 0 else None,
            api_scope=raw['read_or_send_scope'], reference='matched native RAW from this run',
            compression_ratio=raw['transmitted_payload_bytes']/lc['transmitted_payload_bytes'] if raw['scene'] == 'pd' else None,
            compression_ratio_scope='total actual P/D payload' if raw['scene'] == 'pd' else 'Not inferred from GET traffic: residency/read counts can differ',
            codec_only_causality=False, accuracy_verified=False))
    rt.write(work/'RESULTS.json', dict(results=rows, comparisons=comparisons))
    with (work/'COMPARISON.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(json.dumps(comparisons, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    aggregate(sys.argv[1])
