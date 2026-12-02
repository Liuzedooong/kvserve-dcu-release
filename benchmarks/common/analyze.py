"""Summarize real run evidence; unknown graph/network evidence remains unknown."""
import collections,json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import normalize_arm,read,write

def lines(p):return [json.loads(v) for v in p.read_text().splitlines() if v.strip()]
def union_seconds(windows):
    end=None;total=0
    for a,b in sorted(windows):
        if b<=a:continue
        if end is None or a>end:total+=b-a
        elif b>end:total+=b-end
        end=max(b,end or b)
    return total/1e9

def analyze(work):
    work=Path(work);plan=read(work/'PLAN.json')
    if plan['scene']=='pd':
        client=[json.loads(v) for v in (work/'client.log').read_text().splitlines() if v.startswith('{')]
        qs=[q for q in client if q.get('event')=='request' and not q.get('warmup')]
        waves=[q for q in client if q.get('event')=='summary' and not q.get('warmup')]
        assert qs and waves and all(q['output_tokens']==plan['output'] for q in qs)
        window=(max(q['submit_ns']+round(q['request_ms']*1e6) for q in qs)-min(q['submit_ns'] for q in qs))/1e9
        ttft = sorted(q['ttft_ms'] for q in qs)
        evidence={}
        for d in work.glob('evidence-*'):
            log=(d/'model.log').read_text(errors='replace')
            caps=[q for p in d.glob('graph-capture-rank*.jsonl') for q in lines(p)]
            evidence[d.name]=dict(prefill_capture_count=sum(q.get('phase')=='PrefillCudaGraphRunner' for q in caps),decode_capture_count=sum(q.get('phase')=='DecodeCudaGraphRunner' for q in caps),prefill_actual_graph_seen=any('Prefill batch' in v and 'cuda graph: True' in v for v in log.splitlines()),decode_actual_graph_seen=any('Decode batch' in v and 'cuda graph: True' in v for v in log.splitlines()),ib_requested='shca_0' in json.dumps(read(d/'container.json')),ib_log_mentions=sum('rdma' in v.lower() or 'shca_0' in v.lower() for v in log.splitlines()),network_backend_proven_by_counters=False)
        result=dict(scene=plan['scene'],requests=len(qs),outputs=sum(q['output_tokens'] for q in qs),complete_measured_window_s=window,full_window_output_token_s=sum(q['output_tokens'] for q in qs)/window,request_wave_wall_s=sum(w['jct_s'] for w in waves),client_ttft_mean_s=sum(q['ttft_ms'] for q in qs)/len(qs)/1000,client_ttft_p50_s=statistics.median(ttft)/1000,client_ttft_p95_s=ttft[math.ceil(.95*len(ttft))-1]/1000,client_tpot_mean_s=sum(q['tpot_ms'] for q in qs)/len(qs)/1000,graph_network_evidence=evidence,accuracy_verified=False,notes='Full window includes inter-wave control gaps after warmups; IB log mentions alone do not prove physical link bandwidth. P/D transmit windows require matching sender traces, not invented disk GET metrics.')
    else:
        s=read(work/('run-'+plan['tag'])/'summary.json')
        qs=[q for q in lines(work/('run-'+plan['tag'])/'requests.jsonl') if q['turn']>0]
        assert len(qs)==plan['concurrency']*plan['rounds']
        assert all(q['input_tokens']==plan['length']+500 and q['output_tokens']==16 for q in qs)
        d=next(work.glob('evidence-zedong-q38-lcfull-*'))
        reads=[];ff=[];peaks=[];cap=[]
        tp=plan.get('store_tp',4)
        for rank in range(tp):
            rr=lines(d/f'rank{rank}.jsonl')
            assert not any(q['event'].endswith('_failed') for q in rr)
            bounds=[q for q in rr if q['event']=='cpu_cache_bound'];cap+=bounds
            puts=[q for q in rr if q['event']=='cpu_cache_put'];peaks.append(max((q['resident_bytes'] for q in puts),default=0))
            if bounds:assert peaks[-1]<=bounds[0]['capacity_bytes']
            reads += [q for q in rr if q['event'] in ('native_l3_read','cpu_cache_read') and s['wall_start_ns']<=q['start_ns']<s['wall_end_ns']]
            if rank==0:ff=[q for q in rr if q['event']=='model_host_forward' and s['wall_start_ns']<=q['start_ns']<=s['wall_end_ns']]
        graphs={m:dict(calls=sum(q['mode']==m for q in ff),used=sum(q['mode']==m and q['can_run_graph'] for q in ff)) for m in ('ForwardMode.EXTEND','ForwardMode.DECODE')}
        hist=new=0;ids={q['server_rid'] for q in qs}
        for (rid,start,n),copies in collections.Counter(tuple(v) for a in lines(d/'forward.jsonl') for v in a).items():
            if rid not in ids:continue
            assert copies%tp==0
            hist+=max(0,min(start+n,plan['length'])-start)*(copies//tp)
            new+=max(0,min(start+n,plan['length']+500)-max(start,plan['length']))*(copies//tp)
        assert new==500*len(qs)
        result=dict(scene=plan['scene'],requests=len(qs),full_window_output_token_s=s['continuous_output_tokens_per_s'],complete_measured_window_s=s['experiment_wall_s'],request_window_output_token_s=s['output_tokens_per_s'],client_ttft_mean_s=s['ttft_mean_s'],client_tpot_mean_s=s['tpot_mean_s'],historical_cached_tokens=sum(q['actual_cached_tokens'] for q in qs),historical_recomputed_tokens=hist,actual_new_forward_tokens=new,read_api_activity_union_s=union_seconds([(q['start_ns'],q['end_ns']) for q in reads]),read_payload_bytes=sum(q['payload_bytes'] for q in reads),read_reference='none; no matched baseline measured',read_window_is_pure_hardware_time=False,graph_requested=plan['graph_requested'],actual_graph_by_rank0_batch=graphs,graph_fallbacks={m:v['calls']-v['used'] for m,v in graphs.items()},cpu_capacity=cap,cpu_slot_peak_bytes=peaks,accuracy_verified=False)
    result['arm'] = normalize_arm(plan['arm'])
    from qualify import qualify
    errors=qualify(work,result)
    write(work/'RESULT.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
    if errors:raise RuntimeError(('Execution qualification failed',errors))

if __name__=='__main__':analyze(sys.argv[1])
