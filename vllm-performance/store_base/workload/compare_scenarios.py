"""Paired audit for SSD O_DIRECT and single-budget HBM LRU experiments.

Refuses mismatched inputs, missing scheduler evidence, wrong SSD backing, or
HBM over-budget results. Historical Store+L2 results are NOT accepted.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def read_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def p95(values):
    values = sorted(values)
    if not values:
        raise ValueError('No measured requests')
    v=(len(values)-1)*.95
    l=int(v);r=math.ceil(v)
    return values[l]*(r-v)+values[r]*(v-l) if l!=r else values[l]


def one_arm(root, scenario, suite, arm):
    storage_tag = scenario.replace('_', '-')
    tag = f'{suite}-{storage_tag}-{arm}'
    workload=root/'workload'/f'run-{tag}'
    summary=json.loads((workload/'summary.json').read_text())
    rows=read_jsonl(workload/'requests.jsonl')
    if (summary.get('status')!='complete' or len(rows)!=summary['concurrency']*summary.get('rounds',5)
            or summary['peak_inflight']<summary['concurrency']):
        raise ValueError(f'Incomplete replay {tag}')
    if scenario in ('ssd', 'ssd_l3', 'hbm_cpu_offload'):
        prefix=root/'mooncake_adapter'/f'{tag}-{arm}'
        event_path=Path(str(prefix)+'-events.jsonl')
        schedule_path=Path(str(prefix)+'-scheduler.jsonl')
    else:
        prefix=root/'hbm_capacity'/tag
        event_path=Path(str(prefix)+'-events.jsonl')
        schedule_path=Path(str(prefix)+'-scheduler.jsonl')
    sched=read_jsonl(schedule_path)
    events=read_jsonl(event_path) if event_path.is_file() else []
    if any(item.get('event') in ('fatal_error','fatal_gpu_error','scheduler_observation_missing')
           for item in sched+events):
        raise ValueError(f'Fatal error or missing scheduler event: {tag}')
    if scenario in ('ssd_l3', 'hbm_cpu_offload') and arm == 'mixhq4':
        runtime = [r for r in events if r.get('event') == 'kvserve_runtime']
        if len(runtime) != 1 or runtime[0].get('encode_backend') != 'composable_hip':
            raise ValueError(f'Shared MixHQ runtime was not activated: {tag}')
    if scenario in ('ssd', 'ssd_l3'):
        ssd=[r for r in events if r.get('event')=='ssd_close']
        if len(ssd)!=1 or ssd[0].get('read_calls',0)<=0 or ssd[0].get('physical_read_bytes',0)<=0:
            raise ValueError(f'No physical O_DIRECT SSD reads: {tag}')
        marker=[r for r in events if r.get('event')=='ssd_backend_ready']
        if len(marker)!=1 or not marker[0].get('direct_io'):
            raise ValueError(f'SSD direct-I/O mode was not verified: {tag}')
    else:
        ssd=[]
        if scenario == 'hbm_cpu_offload':
            owner_path = root/'runner'/suite/f'{arm}-owner.json'
            owner = json.loads(owner_path.read_text())
            routes = [r for r in events if r.get('event') == 'provider_route']
            if (len(routes) != 1 or not routes[0].get('verified')
                    or routes[0].get('expected_endpoint') != owner['transfer_endpoint']):
                raise ValueError(f'CPU route verification missing: {tag}')
            if not any(r.get('event') == 'get' and r.get('hits', 0) > 0 and
                       r.get('backend') == 'real_mooncake_store' for r in events):
                raise ValueError(f'No CPU cache restore: {tag}')
        if scenario == 'hbm' and arm != 'raw':
            bound=[r for r in events if r.get('event')=='bound']
            closed=[r for r in events if r.get('event')=='close']
            if len(bound)!=1 or len(closed)!=1:
                raise ValueError(f'Missing HBM budget evidence: {tag}')
            b=bound[0];c=closed[0]
            if (not b.get('no_l2') or b.get('eviction_policy')!='LRU'
                    or b['charged_bytes']>b['budget_bytes']
                    or c.get('put_rejected')):
                raise ValueError(f'HBM LRU or physical budget invalid: {tag}')
    stems={}
    for i,r in enumerate(rows):
        ids={e['data']['id'] for e in r.get('events',[]) if e.get('data',{}).get('id')}
        if r.get('status')!='ok' or len(ids)!=1:
            raise ValueError(f'Unmatched/non-OK completion at {i}: {tag}')
        stems[ids.pop()+'-0']=i
    joined=defaultdict(list)
    for e in sched+events:
        req_id=e.get('request_id')
        if not req_id:
            continue
        matches=[i for stem,i in stems.items() if req_id==stem or req_id.startswith(stem+'-')]
        if len(matches)!=1:
            raise ValueError(f'Unmatched request event {req_id}')
        joined[matches[0]].append(e)
    details=[]
    for i,req in enumerate(rows):
        forward=[r for r in joined[i] if r.get('event')=='forward_completed']
        gets=[r for r in joined[i] if r.get('event')=='get']
        if not forward:
            raise ValueError(f'Missing model-forward evidence: {tag}, {req["request_id"]}')
        historical=int(req['historical_prefix_tokens'])
        historical_forward=sum(max(0,min(int(e['forward_end']),historical)-
                                    min(int(e['forward_start']),historical)) for e in forward)
        details.append({'request_id':req['request_id'],'prompt_sha256':req['prompt_sha256'],
                        'output_token_ids':req['output_token_ids'],
                        'output_tokens':len(req['output_token_ids']),
                        'ttft_s':req['first_token_ttft_s'],'jct_s':req['e2e_s'],
                        'historical_forward_tokens':historical_forward,
                        'restored_tokens':sum(int(e.get('restored_tokens',0)) for e in gets),
                        'get_misses':sum(int(e.get('misses',0)) for e in gets),
                        'get_payload_bytes':sum(int(e.get('returned_payload_bytes',
                                                        e.get('payload_bytes',0))) for e in gets)})
    measured=details[summary['warmup']:]
    result={'tag':tag,'arm':arm,'scenario':scenario,'summary':summary,
            'ttft_p95_s':p95([r['ttft_s'] for r in measured]),
            'historical_forward_tokens':sum(r['historical_forward_tokens'] for r in measured),
            'restored_tokens':sum(r['restored_tokens'] for r in measured),
            'get_misses':sum(r['get_misses'] for r in measured),
            'get_payload_bytes':sum(r['get_payload_bytes'] for r in measured)}
    result['output_throughput_tokens_per_s'] = sum(r['output_tokens'] for r in measured) / summary['wall_s']
    if scenario in ('ssd_l3', 'hbm_cpu_offload') and not (result['restored_tokens'] and result['get_payload_bytes']):
        raise ValueError(f'The timed workload did not restore offloaded KV: {tag}')
    if scenario == 'hbm_cpu_offload':
        result['cpu_segment_bytes'] = owner['segment_bytes']
        result['cpu_provider'] = owner['transfer_endpoint']
        bounds = [r for r in events if r.get('event') == 'bound']
        if len(bounds) != 1 or not 0 < bounds[0].get('active_bf16_bytes', 0) <= 24 * 2**30:
            raise ValueError(f'Invalid active HBM allocation: {tag}')
        result['active_bf16_bytes'] = bounds[0]['active_bf16_bytes']
    if ssd:
        result['ssd_direct_io']={k:ssd[0].get(k) for k in
          ('read_calls','write_calls','physical_read_bytes','physical_write_bytes',
           'read_ns','write_ns','evictions')}
    if scenario=='hbm' and arm!='raw':
        result['hbm_bound']=bound[0]
        result['hbm_close']=closed[0]
    return result,details


def compare(root, scenario, suite, profiles):
    baseline,raw=one_arm(root,scenario,suite,'raw')
    outcomes={'scenario':scenario,'suite':suite,'baseline':baseline,'compressed':{}}
    for profile in profiles:
        current,test=one_arm(root,scenario,suite,profile)
        if (baseline['summary']['trace_sha256']!=current['summary']['trace_sha256']
                or len(raw)!=len(test)
                or any(r['request_id']!=t['request_id'] or
                       r['prompt_sha256']!=t['prompt_sha256'] for r,t in zip(raw,test))):
            raise ValueError('Inconsistent baseline/compressed requests or trace')
        if scenario == 'hbm_cpu_offload' and baseline['cpu_segment_bytes'] != current['cpu_segment_bytes']:
            raise ValueError('CPU capacity differs between the paired arms')
        if scenario == 'hbm_cpu_offload' and baseline['active_bf16_bytes'] != current['active_bf16_bytes']:
            raise ValueError('Active GPU KV allocation differs between the paired arms')
        n=baseline['summary']['warmup']
        exact=sum(r['output_token_ids']==t['output_token_ids']
                  for r,t in zip(raw[n:],test[n:]))
        first=sum(r['output_token_ids'][:1]==t['output_token_ids'][:1]
                  for r,t in zip(raw[n:],test[n:]))
        current['exact_outputs']=exact
        current['same_first_token']=first
        current['measured_count']=len(test)-n
        current['throughput_speedup']=current['summary']['throughput_requests_per_s']/baseline['summary']['throughput_requests_per_s']
        current['output_throughput_speedup'] = (
            current['output_throughput_tokens_per_s'] / baseline['output_throughput_tokens_per_s']
        )
        current['ttft_speedup']=baseline['summary']['ttft_p50_s']/current['summary']['ttft_p50_s']
        # SSD speedup is not pure I/O speedup when cache-hit work differs.
        current['interpretation']='E2E with observed cache restoration/recomputation, not codec-only speedup'
        outcomes['compressed'][profile]=current
    return outcomes


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scenario',choices=('ssd','ssd_l3','hbm_cpu_offload','hbm'),required=True)
    p.add_argument('--suite',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profiles',nargs='*',default=None)
    args=p.parse_args()
    if args.profiles is None:
        args.profiles=[name for name in ('int4','int8','mixhq4','mixhq4plain')
                       if (args.root/'workload'/
                           f"run-{args.suite}-{args.scenario.replace('_', '-')}-{name}"/'summary.json').is_file()]
    if not args.profiles or len(set(args.profiles))!=len(args.profiles):
        p.error('At least one unique compressed profile is required')
    data=compare(args.root,args.scenario,args.suite,args.profiles)
    args.out.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'scenario':args.scenario,'suite':args.suite,
                      'throughput_rps':{k:v['summary']['throughput_requests_per_s'] for k,v in
                                        [('raw',data['baseline'])]+list(data['compressed'].items())},
                      'ttft_s':{k:v['summary']['ttft_p50_s'] for k,v in
                                [('raw',data['baseline'])]+list(data['compressed'].items())}},indent=2))


if __name__=='__main__':
    main()
