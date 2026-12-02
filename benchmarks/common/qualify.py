"""Qualify execution separately from performance; a cache hit is not a restoration test."""
import collections,importlib.util,json,re
from pathlib import Path
from runtime import read,write

def rows(p):
    return [json.loads(s) for s in Path(p).read_text(errors='replace').splitlines() if s.startswith('{')]

def physical_reads(snapshot):
    total=0
    for line in snapshot['text'].splitlines():
        fields=line.split()
        if not fields or ':' not in fields[0]:continue
        if snapshot['kind']=='cgroup_v1' and len(fields)==3 and fields[1]=='Read':total+=int(fields[2])
        elif snapshot['kind']=='cgroup_v2':
            total+=sum(int(x.split('=',1)[1]) for x in fields[1:] if x.startswith('rbytes='))
    return total

def coalesced_batches(text, waves, tp=2):
    """Match actual Prefill forward room sets independently on all P/D ranks."""
    pattern = re.compile(r"\bTP(\d+)\b.*QWEN_KV_LAYER_READY (\{.*\})")
    batches = collections.Counter()
    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            record = json.loads(match[2])
            batches[int(match[1]), frozenset(record["rooms"])] += 1
    return [
        {str(rank): batches[rank, frozenset(wave["rooms"])] for rank in range(tp)}
        for wave in waves
    ]


def qualify(work,result):
    p=read(work/'PLAN.json');errors=[];checks={}
    def check(key,ok,detail=None):
        checks[key]={'passed':bool(ok),'detail':detail}
        if not ok:errors.append(key)
    if p['scene']=='pd':
        tp=p.get('pd_tp',2)
        data=rows(work/'client.log')
        qs=[q for q in data if q.get('event')=='request' and not q.get('warmup')]
        waves=[q for q in data if q.get('event')=='summary' and not q.get('warmup')]
        check('request_count',len(qs)==p.get('requests_per_round',20)*p['rounds'] and len(waves)==p['rounds'],len(qs))
        check('unique_rooms',len({q['room'] for q in qs})==len(qs))
        total_length=p['length'] if p.get('pd_coalesced') else p['length']+p.get('new_input',0)
        check('token_counts',all(q['input_tokens']==total_length and q['output_tokens']==len(q['output_ids'])==p['output'] for q in qs))
        check('non_speculative',all(q.get('spec_verify_ct',0)==0 for q in qs))
        if p.get('pd_prefix'):
            hits=[q.get('prefill_cached_tokens',0) for q in qs]
            check('prefill_history_hit',bool(hits) and min(hits)>=p['length']-256,hits)
            result.update(historical_cached_tokens=sum(min(p['length'],n) for n in hits),historical_recomputed_tokens=sum(max(0,p['length']-n) for n in hits),new_input_tokens=500*len(qs),cache_accounting_source='Prefill response cached_tokens; recomputation inferred from cache misses, not a GPU forward timer.')
        spec=importlib.util.spec_from_file_location('pd_comm',work/'kv_comm_stats.py')
        comm=importlib.util.module_from_spec(spec);spec.loader.exec_module(comm)
        profile='fp8-qsa-raw' if p['arm']=='raw' else 'mixhq-qsa-frame48'
        text=(work/(profile+'-prefill.log')).read_text(errors='replace')
        if p.get('pd_coalesced'):
            hit=p['length']-p['new_input']
            hits=[q.get('prefill_cached_tokens') for q in qs]
            check('prefill_history_hit',bool(hits) and all(actual==hit for actual in hits),hits)
            merged=coalesced_batches(text,waves,tp)
            check('one_prefill_forward_per_wave_each_rank',
                  bool(merged) and all(all(n==1 for n in ranks.values()) for ranks in merged),merged)
            result.update(historical_cached_tokens=hit*len(qs),
                          historical_recomputed_tokens=0,new_input_tokens=p['new_input']*len(qs),
                          coalesced_prefill_forward_counts_by_rank=merged,
                          cache_accounting_source='Per-request Prefill cache counts and matching room sets in Prefill forward logs.')
        traffic=[]
        for m in comm.PATTERN.finditer(text):
            v=m.groups();traffic.append((int(v[0]),int(v[1]),v[2],int(v[3]),int(v[8]),int(v[9]),int(v[10])))
        formal=[]
        for wave in waves:
            room=set(wave['rooms']);byroom={q['room']:q for q in qs};begin=min(byroom[r]['submit_ns'] for r in room);end=begin+round(wave['jct_s']*1e9)
            formal.extend(v for v in traffic if v[0] in room or (v[0]==-1 and begin<=v[4]<=end))
        check('rdma_each_request',set(q['room'] for q in qs)==set(v[0] for v in formal if v[0]>=0))
        check('rdma_all_ranks',set(v[1] for v in formal)==set(range(tp)))
        check('rdma_status',bool(formal) and all(v[-1]==0 for v in formal))
        kinds=collections.Counter()
        for v in formal:kinds[v[2]]+=v[3]
        per_request=collections.defaultdict(collections.Counter)
        for room,rank,kind,n,*_ in formal:per_request[(room,rank)][kind]+=n
        if p['arm']=='raw':
            check('native_fp8_wire',kinds['full_attention']>0 and kinds['kvserve_frame']==kinds['gdn_int4']==0,dict(kinds))
            check('native_attention_each_request_each_rank',
                  all(per_request[(q['room'],rank)]['full_attention']>0 for q in qs for rank in range(tp)))
        else:
            check('lc_and_state_wire',kinds['kvserve_frame']>0 and kinds['gdn_int4']>0,dict(kinds))
            check('lc_each_request_each_rank',all(per_request[(q['room'],rank)]['kvserve_frame']>0 and per_request[(q['room'],rank)]['gdn_int4']>0 for q in qs for rank in range(tp)))
            if p.get('pd_coalesced'):
                ready = re.findall(r'QWEN_PACKET127_READY layers=12 rank=(\d+) head=(\d+) hadamard=0 qsa=int4 capacity=(\d+) selected153=1', text)
                check('selected153_all_ranks', {(int(r),int(h)) for r,h,_ in ready} == {(r,r//(tp//2)) for r in range(tp)}, ready)
            formal_rooms={q['room'] for q in qs}
            profiles=collections.defaultdict(set)
            for room,mixhq in re.findall(r'QWEN_KV_BYTES room=(\d+).*? mixhq=(\S+)',text):
                if int(room) in formal_rooms:profiles[int(room)].add(mixhq)
            check('fixed_mixhq_3_2',
                  set(profiles)==formal_rooms and all(v=={'mixhq-head-3-2-v1'} for v in profiles.values()),
                  {room:sorted(v) for room,v in profiles.items()})
        evidence=result['graph_network_evidence']
        for phase in ('prefill','decode'):
            used=any(e[phase+'_actual_graph_seen'] for name,e in evidence.items() if name.endswith('-'+phase))
            if phase=='decode' and p['output']==1 and p['graph_requested']['decode']:
                checks['decode_graph_observed']={'passed':used,'detail':'One output token may complete in Prefill; use --output 4 to exercise Decode Graph.','required':False}
            else:
                check(phase+'_graph_observed',used==p['graph_requested'][phase],used)
            result[phase+'_graph_exercised']=used
        check('prefill_optimized_body',all(h in text for h in ('KV_HC_RMS_ACTIVE','KV_PREFILL_QSA_TOGGLE','QWEN_PREFILL_ACTINT8')))
        result.update(full_window_input_token_s=sum(q['input_tokens'] for q in qs)/result['complete_measured_window_s'],transmitted_payload_bytes=sum(kinds.values()),transmitted_bytes_by_component=dict(kinds),rdma_api_activity_union_s=comm.union_ns([(v[4],v[5]) for v in formal])/1e9)
    else:
        d=next(work.glob('evidence-zedong-q38-lcfull-*'));summary=read(work/('run-'+p['tag'])/'summary.json')
        tp=p.get('store_tp',4)
        allrows=[rows(d/f'rank{rank}.jsonl') for rank in range(tp)]
        budget=[q for rr in allrows for q in rr if q['event']=='bound']
        check('hbm_budget_all_ranks',len(budget)==tp and all(0<q['charged_bytes']<=q['budget']==12<<30 for q in budget))
        read_event='cpu_cache_read' if p['scene']=='hbm_cpu_offload' else 'native_l3_read'
        counts=[];bindings=[];graphs_by_rank={}
        for rr in allrows:
            measured=[q for q in rr if q['event']==read_event and summary['wall_start_ns']<=q['start_ns']<summary['wall_end_ns']]
            counts.append(len(measured));bindings += [q for q in rr if q['event']=='lc67_runtime_bound']
            rank=len(counts)-1
            ff=[q for q in rr if q['event']=='model_host_forward' and summary['wall_start_ns']<=q['start_ns']<=summary['wall_end_ns']]
            graphs_by_rank[rank]={}
            for phase,mode in [('prefill','ForwardMode.EXTEND'),('decode','ForwardMode.DECODE')]:
                calls=[q for q in ff if q['mode']==mode];used=sum(q['can_run_graph'] for q in calls)
                graphs_by_rank[rank][phase]={'calls':len(calls),'used':used}
                check(phase+'_graph_rank'+str(rank),bool(calls) and (used>0)==p['graph_requested'][phase],graphs_by_rank[rank][phase])
            if p['scene']=='ssd_l3':
                check('ssd_sealed_rank'+str(len(counts)-1),all(q['disk_only_keys']==q['objects'] for q in measured) and any(q['event']=='native_disk_barrier' and q['memory_replicas']==0 for q in rr))
            else:
                check('cpu_only_rank'+str(len(counts)-1),not any(q['event'] in ('native_l3_read','native_mooncake_ready') for q in rr))
                capacities=[q['capacity_bytes'] for q in rr if q['event']=='cpu_cache_bound']
                expected=int(p['env']['KVSERVE_CPU_CACHE_GIB'])*2**30
                check('cpu_pool_rank'+str(rank),capacities==[expected],capacities)
        check('lc67_bound_all_ranks',len(bindings)==tp,[q.get('backend') for q in bindings])
        tier_tables=[q.get('mixhq_levels') for q in bindings]
        half=tp//2
        check('fixed_mixhq_3_2_all_ranks',len(bindings)==tp
              and all(q.get('mixhq_profile')=='mixhq-head-3-2-v1' for q in bindings)
              and [q.get('kv_head') for q in bindings]==[0]*half+[1]*half
              and all(isinstance(t,list) and len(t)==12 and set(t)=={2,3} for t in tier_tables)
              and tier_tables[:half]==[tier_tables[0]]*half
              and tier_tables[half:]==[tier_tables[half]]*half
              and all(a+b==5 for a,b in zip(tier_tables[0],tier_tables[half])),tier_tables)
        if tp==8 and p['scene']=='ssd_l3':
            owners=[[e for e in rr if e['event']=='native_mooncake_ready'] for rr in allrows]
            check('rank_owners',all(len(rr)==1 and rr[0]['owner'].endswith(':'+str(28160+rank)) and rr[0]['rdma_device']==f'shca_{rank//2}' for rank,rr in enumerate(owners)))
        cache_dtypes=[q.get('full_cache_dtype') for q in bindings]
        check('fp8_main_kv_all_ranks',cache_dtypes==['fp8_e5m2']*tp,cache_dtypes)
        check('optimized_receive',all(any(q['event']=='native_receive_config' and q['kv_width']==32 and q['kv_depth']==4 for q in rr) for rr in allrows))
        require_restore=p['scene']=='ssd_l3' or p.get('force_cpu_restore')
        if require_restore:check('actual_restoration_all_ranks',all(n>0 for n in counts),counts)
        checks['restoration_observed']={'passed':all(n>0 for n in counts),'detail':counts,'required':require_restore}
        for phase,mode in [('prefill','ForwardMode.EXTEND'),('decode','ForwardMode.DECODE')]:
            g=result['actual_graph_by_rank0_batch'][mode]
            check(phase+'_graph_observed',(g['used']>0)==p['graph_requested'][phase],g)
        check('historical_token_accounting',result['historical_cached_tokens']+result['historical_recomputed_tokens']==p['length']*result['requests'])
        result.update(full_window_input_token_s=summary['continuous_input_tokens_per_s'],full_window_new_input_token_s=500*result['requests']/result['complete_measured_window_s'],restoration_calls_by_rank=counts,actual_graph_by_rank=graphs_by_rank)
        result['graph_disabled_eager_calls']={}
        for phase,mode in [('prefill','ForwardMode.EXTEND'),('decode','ForwardMode.DECODE')]:
            g=result['actual_graph_by_rank0_batch'][mode]
            result['graph_disabled_eager_calls'][mode]=g['calls']-g['used'] if not p['graph_requested'][phase] else 0
            if not p['graph_requested'][phase]:result['graph_fallbacks'][mode]=0
        if p['scene']=='ssd_l3':
            deltas=[physical_reads(w['disk_io_after'])-physical_reads(w['disk_io_before']) for w in summary['waves']]
            check('physical_storage_reads_observed',all(n>0 for n in deltas),deltas)
            result['container_physical_read_bytes_by_wave']=deltas
            result['physical_read_scope']='Container cgroup block reads; may include non-KV ancillary I/O, not a pure KV device timer.'
    result.update(smoke=p.get('smoke',False),formal_performance_qualified=False if p.get('smoke') else None,qualification_errors=errors)
    status=dict(passed=not errors,checks=checks,errors=errors,accuracy_verified=False,smoke=p.get('smoke',False),notes='Performance and execution-path checks only; numerical/semantic equivalence unresolved. Small shared-node runs are not benchmark records.')
    write(work/'QUALIFICATION.json',status)
    return errors
