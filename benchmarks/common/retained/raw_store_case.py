from pathlib import Path
import importlib.util,sys,json,traceback,time,subprocess,os,shutil,re,hashlib
from datetime import datetime
B=Path(os.environ['KVSERVE_COMPARE_OUTPUT'])
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'benchmarks/common'));import runtime as rt

def client_command(w,tier,c,tag,rounds=4,smoke=False,length=65536):
    if not isinstance(rounds,int) or isinstance(rounds,bool) or not 1<=rounds<=4:
        raise ValueError('rounds must be 1..4')
    measured_rounds=1 if smoke else rounds
    cmd=['python3','-u',w/'bench_long.py','--scene','ssd' if tier=='ssd' else 'hbm','--arm','raw','--length',str(length),'--concurrency',c,'--rounds',str(measured_rounds),'--tag',tag]
    if smoke or measured_rounds!=4:cmd+=['--pilot']
    if smoke and tier=='cpu':cmd+=['--force-cpu-restore']
    return cmd


def run(scene,c,smoke=False,rounds=4,*,tp=4,length=65536,graph='decode',store_ip='10.6.14.38'):
    # Validate before creating directories or starting a service.
    if not isinstance(rounds,int) or isinstance(rounds,bool) or not 1<=rounds<=4:
        raise ValueError('rounds must be 1..4')
    measured_rounds=1 if smoke else rounds
    tier='ssd' if scene=='ssd_l3' else 'cpu'
    tag=os.environ['KVSERVE_COMPARE_CASE_TAG']
    w=B/tag;w.mkdir(exist_ok=False)
    shutil.copytree(ROOT/'kvserve/adapters/raw_store',w/'raw_compat')
    for name in ('bench_long.py','bench-full.py'):shutil.copyfile(ROOT/'benchmarks/common'/name,w/name)
    shutil.copyfile(ROOT/'benchmarks/common/io_snapshot.py',w/'cross_runtime.py')
    (w/'data').symlink_to(ROOT/'benchmarks/data',target_is_directory=True)
    control=w/('control-'+tag);control.mkdir()
    if tier=='ssd':(control/'seal-native-ssd').touch()
    plan=dict(scene=scene,arm='raw',baseline='vendor_compat_noopt_storage',length=length,new_input=500,output=16,concurrency=c,rounds=measured_rounds,smoke=smoke,forced_cpu_restore=smoke and tier=='cpu',graph=dict(decode=graph=='decode',prefill=False),tp=tp,store_tp=tp,cards='4,5,6,7' if tp==4 else '0,1,2,3,4,5,6,7',rank_hbm_gib=12,rank_cpu_gib=16 if tier=='cpu' else None,source_shared_directory_unchanged=True,correctness_manifest=json.loads((w/'raw_compat/MANIFEST.json').read_text()))
    rt.write(w/'PLAN.json',plan)
    env=rt.clean_environment();env.update(KVSERVE_JOB_ID=os.environ['SLURM_JOB_ID'],KVSERVE_PORT='18953',KVSERVE_RELEASE_COMMON=str(ROOT/'benchmarks/common'),KVSERVE_ROLE=rt.ROLE,KVSERVE_CACHE_TIER=tier)
    model='zedong-q38-lcfull-'+tag;master='kvserve-unified-master-'+tag
    try:
        if tier=='ssd':rt.checked(['bash',ROOT/'benchmarks/common/start_master.sh',master],env=env)
        rt.checked(['python3',Path(__file__).with_name('launch_raw_store.py'),w,tier,'--concurrency',c,'--tag',tag,'--tp',tp,'--length',length,'--graph',graph,'--host',store_ip],env=env)
        rt.ready(model,18953)
        cmd=client_command(w,tier,c,tag,rounds=rounds,smoke=smoke,length=length)
        with (w/'client.log').open('x') as f:rt.checked(cmd,cwd=w,env=env,stdout=f,stderr=subprocess.STDOUT)
    finally:
        rt.collect(w,model,tp)
        if tier=='ssd':rt.stop_master(master)
        p=w/(tag+'.volume')
        if p.exists():
            volume=p.read_text().strip();info=rt.read_json_command(['docker','volume','inspect',volume])[0]
            assert info['Labels']['scnet.role']==rt.ROLE
            rt.checked(['docker','volume','rm',volume])
    summary=json.loads((w/('run-'+tag)/'summary.json').read_text())
    evidence=w/('evidence-'+model)
    by_rank=[[json.loads(line) for line in (evidence/f'rank{rank}.jsonl').read_text().splitlines()] for rank in range(tp)]
    events=[e for rr in by_rank for e in rr]
    bounds=[e for e in events if e['event']=='bound']
    checks=dict(requests=summary['count']==c*measured_rounds,input=summary['prompt_min']==summary['prompt_max']==length+500,
        bound_all_ranks=len(bounds)==tp and {v['rank'] for v in bounds}==set(range(tp)),full_state_coverage=all(e['main_layers']==e['qsa_layers']==12 and e['gdn_layers']==36 and e['ple_included'] for e in bounds),
        budget=all(e['charged_bytes']<=12<<30 for e in bounds),no_model_overlays=all(not e['added_model_performance_overlays'] for e in bounds))
    logs=(evidence/'model.log').read_text(errors='replace')
    # The image's own batch logger proves usage without modifying graph code.
    # Exclude boundary seconds for formal runs because its timestamps have
    # one-second resolution. Smoke usage may be observed over the whole run.
    offset=time.time()-time.monotonic();lo=summary['wall_start_ns']/1e9+offset;hi=summary['wall_end_ns']/1e9+offset
    flags=[]
    for stamp,phase,used in re.findall(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\n]*?\] (Prefill|Decode) batch[^\n]*cuda graph: (True|False)',logs,re.M):
        epoch=datetime.strptime(stamp,'%Y-%m-%d %H:%M:%S').timestamp()
        if smoke or lo+1<=epoch<=hi-1:flags.append((phase,used))
    dg=[used for phase,used in flags if phase=='Decode'];pg=[used for phase,used in flags if phase=='Prefill']
    checks.update(actual_decode_graph=bool(dg) and ('True' in dg)==(graph=='decode'),actual_prefill_graph_off='True' not in pg)
    checks['compat_sources_unchanged']=all(hashlib.sha256((w/'raw_compat'/rel).read_bytes()).hexdigest()==sha for rel,sha in plan['correctness_manifest']['files'].items())
    ci=json.loads((evidence/'container.json').read_text())[0]
    mounts=[v['Destination'] for v in ci['Mounts'] if '/dist-packages/' in v['Destination']]
    checks['pinned_image']=ci['Image']==rt.IMAGE
    checks['only_three_correctness_overlays']=len(mounts)==3 and all(v.endswith(('mem_cache/registry.py','components/mamba_component.py','unified_cache/unified_cache_linker.py')) for v in mounts)
    prohibited=('QWEN_','SGLANG_USE_','SGLANG_FORCE_','GPU_MAX_HW_QUEUES=','W8A8_SUPPORT_METHODS=')
    checks['no_added_performance_env']=not any(v.startswith(prohibited) for v in ci['Config']['Env'])
    measured_reads=[e for e in events if e['event']==('native_l3_read' if tier=='ssd' else 'cpu_cache_read') and summary['wall_start_ns']<=e['start_ns']<summary['wall_end_ns']]
    if tier=='ssd':
        from qualify import physical_reads
        checks['disk_only_measured_gets']={e['rank'] for e in measured_reads}==set(range(tp)) and all(e['objects']==e['disk_only_keys'] for e in measured_reads)
        checks['physical_storage_reads']=all(physical_reads(v['disk_io_after'])>physical_reads(v['disk_io_before']) for v in summary['waves'])
        if tp==8:
            owners=[e for e in events if e['event']=='native_mooncake_ready']
            checks['rank_owners']=len(owners)==tp and all(e['owner'].endswith(':'+str(28160+e['rank'])) and e['rdma_device']==f"shca_{e['rank']//2}" for e in owners)
    if tier=='cpu':
        checks['cpu_pools_all_ranks']=all([e['capacity_bytes'] for e in rr if e['event']=='cpu_cache_bound']==[16<<30] for rr in by_rank)
        checks['cpu_only']=not any(e['event'] in ('native_l3_read','native_mooncake_ready') for e in events)
    if smoke:
        reads=[e for e in events if e['event']==('native_l3_read' if tier=='ssd' else 'cpu_cache_read')]
        checks['restore_exercised']=bool(reads)
        if tier=='ssd':checks['physical_ssd_only']=all(e['objects']==e['disk_only_keys'] for e in reads)
    rt.write(w/'QUALIFICATION.json',dict(passed=all(checks.values()),checks=checks,graph_observed=dict(decode=dg,prefill=pg),graph_evidence_scope='native batch logs; interior of formal wall window (edge seconds excluded)' if not smoke else 'native batch logs over smoke service lifetime',accuracy_verified=False))
    assert all(checks.values()),checks
    rt.write(w/'RUN_EXIT.json',dict(success=True))
    print('DONE',tag,summary['continuous_output_tokens_per_s'],flush=True)
