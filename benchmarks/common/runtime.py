"""Materialize tested adapters into an isolated run directory; never edit source snapshots."""
import hashlib,importlib.util,json,os,re,shutil,subprocess,time
from pathlib import Path

import pd_code

ROOT=Path(__file__).resolve().parents[2]
if os.name=='nt' and not str(ROOT).startswith('\\\\?\\'):ROOT=Path('\\\\?\\'+str(ROOT))
ROLE='kvserve-unified-20261126'
IMAGE='sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5'
STORE_HOSTS={'f14r2n18':'10.6.14.38','f14r2n19':'10.6.14.39'}
MODEL='/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp'

def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def checked(a,**kw):return subprocess.run(list(map(str,a)),check=True,**kw)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

BENCHMARK_ARMS = ('raw', 'kvserve')

def normalize_arm(arm):
    # Accept the old name at the input boundary for scripts and archived runs.
    if arm == 'lc':
        arm = 'kvserve'
    if arm not in BENCHMARK_ARMS:
        raise ValueError(f'Unknown benchmark arm: {arm}')
    return arm

def parse_ib_devices(value):
    if value.startswith('{'):
        mapping = json.loads(value)
        if not isinstance(mapping, dict) or not mapping or any(
            not re.fullmatch(r'[0-7]', gpu) or not isinstance(device, str)
            or not re.fullmatch(r'shca_[0-3]', device) for gpu, device in mapping.items()
        ):
            raise ValueError('expected mapping from each logical GPU id to one shca_0 through shca_3')
        return json.dumps(mapping, sort_keys=True, separators=(',',':'))
    devices = value.split(',')
    if len(devices) != len(set(devices)) or not all(re.fullmatch(r'shca_[0-3]', i) for i in devices):
        raise ValueError('expected distinct IB devices from shca_0 to shca_3')
    return value


def validate_ib_gpu_map(value, tp):
    if tp == 8 and not value.startswith('{') and ',' in value:
        raise ValueError('TP8 requires one HCA per GPU: use a GPU map or one shared HCA')
    if value.startswith('{') and set(json.loads(value)) != set(map(str, range(tp))):
        raise ValueError(f'Mooncake HCA map must cover every logical GPU 0..{tp-1}')


def clean_environment():
    # Experimental knobs must come from the saved plan, never the invoking shell.
    return {k:v for k,v in os.environ.items() if not k.startswith(('KVSERVE_','KVOPT_','QWEN_','GPU_MAX_HW_QUEUES'))}

def prepare(a):
    work=Path(a.workdir).resolve()
    if os.name=='nt' and not str(work).startswith('\\\\?\\'):work=Path('\\\\?\\'+str(work))
    work.mkdir(parents=True,exist_ok=False)
    files=read(ROOT/'kvserve/FILE_MAP.json')['pd' if a.scene=='pd' else 'store']
    manifest=read(ROOT/'MANIFEST.json')['files']
    for source in set(files.values()):assert digest(ROOT/source)==manifest[source],source
    for target,source in files.items():
        dst=work/target;dst.parent.mkdir(parents=True,exist_ok=True)
        if a.scene!='pd' and target.startswith('native/'):
            # This points only into this independent, hash-checked release.
            # The launcher copies bytes into its read-only runtime snapshot.
            os.symlink(ROOT/source,dst)
        else:shutil.copyfile(ROOT/source,dst)
    if a.scene=='pd':
        prepare_pd(work,a)
    else:
        for name in ('bench_long.py','bench-full.py'):
            shutil.copyfile(ROOT/'benchmarks/common'/name,work/name)
        os.symlink(ROOT/'benchmarks/data',work/'data',target_is_directory=True)
        shutil.copyfile(ROOT/'benchmarks/common/launch_store.sh',work/'start.sh')
        shutil.copyfile(ROOT/'benchmarks/common/io_snapshot.py',work/'cross_runtime.py')
        shutil.copyfile(ROOT/'benchmarks/common/store_build_receipt.py',work/'build_receipt.py')
        # Record the materialized native libraries and their release manifest hashes.
        spec=importlib.util.spec_from_file_location('receipt',work/'build_receipt.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        assert m.binaries()=={name:manifest[files[name]] for name in m.LIBRARIES}
        write(work/'BUILD_RECEIPT.json',dict(sources=m.sources(),binaries=m.binaries(),materialized_from_release=True))
    plan=make_plan(a,work)
    plan['test_group'] = a.arm
    if a.scene == 'pd' and a.arm == 'kvserve':
        plan['pd_code'] = pd_code.materialize(ROOT, work, plan, environment(plan),
                                              {'prefill': a.prefill_numa, 'decode': a.decode_numa})
    write(work/'PLAN.json',plan)
    return work,plan

def prepare_pd(work,a):
    shutil.copyfile(ROOT/'benchmarks/pd/launch_worker.sh',work/'worker.sh')
    client=work/'client_qwen.py'
    s=client.read_text(encoding='utf-8').replace('PREFILL = "http://12.6.14.38:40202"','PREFILL = os.environ["KVSERVE_PD_PREFILL_URL"]').replace('DECODE = "http://12.6.14.39:40203"','DECODE = os.environ["KVSERVE_PD_DECODE_URL"]')
    client.write_text(s,encoding='utf-8')
    p=work/'hotpot-client.py';s=p.read_text(encoding='utf-8')
    s=s.replace('OUTPUT = 8','OUTPUT = int(os.environ.get("KVSERVE_PD_OUTPUT", "8"))')
    s=s.replace('"bootstrap_host": "12.6.14.38"','"bootstrap_host": os.environ["KVSERVE_PD_PREFILL_IP"]').replace('"bootstrap_port": 40204','"bootstrap_port": int(os.environ["KVSERVE_PD_BOOTSTRAP_PORT"])')
    s=s.replace('assert set(data)=={4096,8192,20480}, list(data)','assert set(data)==set(LENGTHS), list(data)')
    s=s.replace('data=prompts()', 'data={length:items[:int(os.environ.get("KVSERVE_PD_REQUESTS", "20"))] for length,items in prompts().items()}')
    s=s.replace('items=data[length]','items=data[length][:int(os.environ.get("KVSERVE_PD_REQUESTS", "20"))]')
    s=s.replace('max_workers=40','max_workers=2*int(os.environ.get("KVSERVE_PD_CONCURRENCY", "20"))').replace('max_workers=20','max_workers=int(os.environ.get("KVSERVE_PD_CONCURRENCY", "20"))')
    s=s.replace('assert len(rows)==20','assert len(rows)==int(os.environ.get("KVSERVE_PD_REQUESTS", "20"))')
    s=s.replace('warmup=warmup,concurrency=20','warmup=warmup,concurrency=int(os.environ.get("KVSERVE_PD_CONCURRENCY", "20"))')
    s=s.replace('batch(4096,warmup=True)','batch(LENGTHS[0],warmup=True)').replace('for length in (4096,8192,20480):','for length in LENGTHS:')
    s=s.replace('for order in ((4096,8192,20480),(8192,20480,4096),(20480,4096,8192)):', 'for order in [LENGTHS[i%len(LENGTHS):]+LENGTHS[:i%len(LENGTHS)] for i in range(int(os.environ.get("KVSERVE_PD_ROUNDS", "3")))]:')
    p.write_text(s,encoding='utf-8')
    (work/'traces').mkdir()
    if a.pd_coalesced:
        shutil.copyfile(ROOT/'benchmarks/pd/coalesced_client.py',work/'hotpot-client.py')
    elif a.pd_prefix:
        shutil.copyfile(ROOT/'benchmarks/pd/prefix_client.py',work/'hotpot-client.py')
        os.symlink(ROOT/'benchmarks/data',work/'data',target_is_directory=True)

def make_plan(a,work):
    graph=dict(prefill=a.graph in ('both','prefill'),decode=a.graph in ('both','decode'))
    tag=a.tag
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,70}',tag)
    env=clean_environment()
    env.update(KVOPT_VARIANT='graph' if graph['decode'] else 'baseline',KVSERVE_PREFILL_GRAPH=str(int(graph['prefill'])),KVSERVE_JOB_ID=a.job_id,KVSERVE_ROLE=ROLE,KVSERVE_PORT=str(a.port),KVSERVE_BENEFIT_NODE=a.node,KVSERVE_PHYSICAL_CARDS=a.cards,KVSERVE_NODE_RANK='0',KVSERVE_PREFIX_TOKENS=str(a.length),KVSERVE_CONTEXT_LENGTH=str(a.length+1024),KVSERVE_PREFILL_BUCKETS=a.prefill_buckets or ('500 1000 1500 2000 2500 3000 3500 4000 4500 5000' if a.scene!='pd' else '4096 8192 16384 32768'),KVSERVE_COMPARE_CODEC='lc67',KVSERVE_QSA_SAFE_SCATTER='1',KVSERVE_DEFERRED_INDICES='0',KVSERVE_HBM_RUNTIME_CONFIG='0',KVSERVE_PROFILE_LAYER_WAIT='1',KVSERVE_LC67_HW_QUEUES='2',KVSERVE_SCHEDULE_POLICY='fcfs',KVSERVE_NATIVE_READERS='4',KVSERVE_NATIVE_KV_DEPTH='4',KVSERVE_SSD_DEPTH='2',KVSERVE_SSD_KV_WIDTH='32',KVSERVE_SSD_READERS='2',KVSERVE_NUMA_TRANSPORT='off',KVSERVE_MC_MASTER_HOST=a.store_ip,KVSERVE_MODEL_PATH=a.model)
    if a.scene!='pd':env['KVSERVE_STORE_TP']=str(a.store_tp)
    if a.scene=='hbm_cpu_offload':env.update(KVSERVE_CACHE_TIER='cpu',KVSERVE_CPU_CACHE_GIB=str(a.cpu_gib or (8 if a.length<=131072 else 16)))
    else:env['KVSERVE_CACHE_TIER']='ssd'
    if a.scene=='pd':
        env.update(KVSERVE_PD_TP=str(a.pd_tp), KVSERVE_PD_IB=a.pd_ib,
                   KVSERVE_PD_MAMBA_SLOTS=str(max(120, 6*a.concurrency)))
        env.update(QWEN_TEST_DECODE_NORMAL='1',QWEN_AUDIT_DECODE_ROUTE='1',QWEN_4K_FLUSH_BEFORE_FORWARD='1',QWEN_4K_COALESCE_BS='8',QWEN_4K_PREFILL_BUDGET='32768',QWEN_TEST_DECODE_TOP4='0',QWEN_SCHEDULE_QSA_FAST='0',QWEN_AUDIT_QSA_ROPE='0',QWEN_AUDIT_PREFILL_NORMAL='0',QWEN_TUNE_SPARSE_GQA='1',QWEN_TUNE_QSA='qsa4k',QWEN_TUNE_AR='aiter-large',QWEN_MOE_FUSED_INT8='1',QWEN_MOE_ROUTE_SORT='1',QWEN_PREFILL_MOE_TOP4='1',QWEN_4K_MAX_RUNNING=str(a.concurrency),QWEN_4K_COALESCE='1',QWEN_4K_MOE_TRIAL='4k-shape',QWEN_4K_COALESCE_DELAY='75',QWEN_4K_COALESCE_SETTLE='25',QWEN_4K_COALESCE_BURST='100',QWEN_SPLIT_DECODE_GRAPH=str(int(graph['decode'])),QWEN_BENCH_CHUNK='-1',QWEN_BENCH_MAX_PREFILL='32768',QWEN_BENCH_PREFILL_MEM_FRACTION='0.65',QWEN_BENCH_FRAME_MIB='98',QWEN_BENCH_PIPELINE='on',KVSERVE_PD_PREFILL_IP=a.prefill_ip,KVSERVE_PD_DECODE_IP=a.decode_ip,KVSERVE_PD_PREFILL_URL=f'http://{a.prefill_ip}:{a.port}',KVSERVE_PD_DECODE_URL=f'http://{a.decode_ip}:{a.port+1}',KVSERVE_PD_BOOTSTRAP_PORT=str(a.port+2),KVSERVE_PD_DECODE_CARDS=a.decode_cards,KVSERVE_PD_REQUESTS=str(a.requests or 20),KVSERVE_PD_CONCURRENCY=str(a.concurrency),KVSERVE_PD_OUTPUT=str(a.output),KVSERVE_PD_ROUNDS=str(a.rounds),QWEN_TUNE_LENGTHS=str(a.length),QWEN_BENCH_PROFILE='fp8-qsa-raw' if a.arm=='raw' else 'mixhq-qsa-frame48',KVSERVE_RUN_TAG=tag)
    if a.scene=='pd' and not (a.pd_prefix or a.pd_coalesced):
        env.update(KVSERVE_PD_CONTEXT_LENGTH=str(a.pd_context_length),
                   QWEN_BENCH_CHUNK=str(a.pd_chunk_size),QWEN_BENCH_MAX_PREFILL=str(a.pd_max_prefill_tokens),
                   QWEN_4K_PREFILL_BUDGET=str(a.pd_max_prefill_tokens),
                   KVSERVE_PD_PACKET127=str(int(a.arm=='kvserve' and a.pd_codec=='fp8-v127')),
                   QWEN_BENCH_TRACE='0',KVSERVE_PD_FULL_INPUT='1')
    if a.scene=='pd' and a.pd_prefix:
        env.update(KVSERVE_PD_PREFIX_HIT='1',QWEN_BENCH_PREFILL_MEM_FRACTION='0.85',QWEN_TUNE_DEFER_KV='1',QWEN_BENCH_CHUNK='8192',QWEN_BENCH_MAX_PREFILL='32768',KVSERVE_PD_CONTEXT_LENGTH=str(a.length+1024))
    if a.pd_coalesced:
        env['KVSERVE_PD_PACKET127']=str(int(a.arm=='kvserve' and a.pd_codec=='fp8-v127'))
        env.update(
            KVSERVE_PD_COALESCED='1',KVSERVE_PD_WARMUP_ROUNDS='0' if a.smoke else str(a.pd_warmups),
            KVSERVE_PD_PREFIX_HIT='1',KVSERVE_PD_CONTEXT_LENGTH=str(a.length+512),
            QWEN_BENCH_PREFILL_MEM_FRACTION='0.73',QWEN_TUNE_DEFER_KV='1',
            QWEN_BENCH_CHUNK='32768',QWEN_BENCH_MAX_PREFILL='32768',
            QWEN_BENCH_FRAME_MIB='128',QWEN_BENCH_TRACE='0',
            QWEN_4K_COALESCE_BS=str(a.concurrency),QWEN_4K_COALESCE_DELAY='450',
            QWEN_4K_COALESCE_SETTLE='400',QWEN_4K_COALESCE_BURST='1200',
        )
    if a.scene=='pd' and a.arm=='kvserve' and a.pd_coalesced:
        candidate='early' if a.pd_lc_early_prefix else ('bulk'+str(a.pd_lc_frame_pages) if a.pd_lc_submit=='bulk' else 'baseline')
        env['KVSERVE_PD_E2E_CANDIDATE']=candidate
        env['KVSERVE_PD_REUSE_VERIFY']=str(int(a.pd_lc_prefix_reuse_verify))
        env['KVSERVE_PD_BULK_ENCODE']=str(int(a.pd_lc_submit=='bulk'))
        env['KVSERVE_PD_FRAME_PAGES']=str(a.pd_lc_frame_pages)
        env['QWEN_TUNE_DEFER_KV']='0' if candidate=='early' else '1'
        env['KVSERVE_PD_EARLY_PREFIX']='1' if candidate=='early' else '0'
    env.update(KVSERVE_SMOKE=str(int(a.smoke)),KVSERVE_LC67_NUMA_TRANSPORT='local')
    env['KVSERVE_NUMA_TRANSPORT']='local' # LC launcher used this historical profile; make it explicit.
    public={k:v for k,v in env.items() if k.startswith(('KVSERVE_','KVOPT_','QWEN_'))}
    if a.scene=='pd':
        server=['bash',str(work/'worker.sh'),str(work),public.get('QWEN_BENCH_PROFILE','ssd')]
    else:
        server=['bash',str(work/'start.sh'),str(work),str(a.concurrency),tag]
    return dict(scene=a.scene,tag=tag,workdir=str(work),role=ROLE,image=IMAGE,model=a.model,arm=a.arm,length=a.length,new_input=128 if a.pd_coalesced else 0 if a.scene=='pd' and not a.pd_prefix else 500,pd_prefix=a.pd_prefix,pd_coalesced=a.pd_coalesced,pd_tp=a.pd_tp if a.scene=='pd' else None,store_tp=a.store_tp if a.scene!='pd' else None,pd_ib=a.pd_ib if a.scene=='pd' else None,output=a.output,concurrency=a.concurrency,rounds=a.rounds,job_id=a.job_id,nodes=[a.node,a.decode_node] if a.scene=='pd' else [a.node],physical_cards=[a.cards,a.decode_cards] if a.scene=='pd' else [a.cards],codec_selected='selected153-61.33-mainKV-QSA',codec_source_scope='microbenchmark, not scenario throughput',graph_requested=graph,graph_override=a.graph!='decode',smoke=a.smoke,force_cpu_restore=a.force_cpu_restore,requests_per_round=a.requests if a.scene=='pd' else a.concurrency,actual_graph_verified=False,accuracy_verified=False,env=public,source_manifest_sha256=digest(ROOT/'MANIFEST.json'),commands=dict(server=server))

def environment(plan):
    e=clean_environment();e.update(plan['env']);return e

def snapshot(tag):
    # Called by the original matched-input client before/after each measured wave.
    name='zedong-q38-lcfull-'+tag
    info=read_json_command(['docker','inspect',name])[0]
    assert info['Config']['Labels']['scnet.role']==ROLE
    for line in Path('/proc/'+str(info['State']['Pid'])+'/cgroup').read_text().splitlines():
        _,ctrl,path=line.split(':',2)
        if not ctrl:
            p=Path('/sys/fs/cgroup')/path.lstrip('/')/'io.stat'
            if p.exists():return dict(kind='cgroup_v2',text=p.read_text(),path=str(p),time_ns=time.monotonic_ns())
        if 'blkio' in ctrl.split(','):
            p=Path('/sys/fs/cgroup/blkio')/path.lstrip('/')/'blkio.throttle.io_service_bytes'
            if p.exists():return dict(kind='cgroup_v1',text=p.read_text(),path=str(p),time_ns=time.monotonic_ns())
    raise RuntimeError('Missing physical I/O counters')

def read_json_command(cmd):return json.loads(subprocess.check_output(cmd,text=True))

def ready(name,port,timeout=2400):
    from urllib.request import urlopen
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if subprocess.check_output(['docker','inspect','-f','{{.State.Running}}',name],text=True).strip()!='true':raise RuntimeError('Model exited; inspect saved logs')
        try:
            with urlopen(f'http://127.0.0.1:{port}/model_info',timeout=2) as f:
                if f.status==200:return
        except OSError:pass
        time.sleep(2)
    raise TimeoutError('Model startup')

def collect(work,name,tp=4):
    info=subprocess.run(['docker','inspect',name],text=True,capture_output=True)
    if info.returncode:return
    cfg=json.loads(info.stdout)[0];assert cfg['Config']['Labels']['scnet.role']==ROLE
    d=work/('evidence-'+name);d.mkdir(exist_ok=True)
    (d/'container.json').write_text(info.stdout)
    with (d/'model.log').open('w') as f:subprocess.run(['docker','logs',name],stdout=f,stderr=subprocess.STDOUT)
    for rank in range(tp):
        for src,dst in [(f'/tmp/qwen38-benefit-rank{rank}.jsonl',f'rank{rank}.jsonl'),(f'/tmp/kvopt-graph-capture-rank{rank}.jsonl',f'graph-capture-rank{rank}.jsonl')]:
            subprocess.run(['docker','cp',name+':'+src,str(d/dst)],capture_output=True)
    subprocess.run(['docker','cp',name+':/tmp/qwen38-forward-rank.jsonl',str(d/'forward.jsonl')],capture_output=True)
    checked(['docker','stop','-t','30',name]);checked(['docker','rm',name])
    tag=name.removeprefix('zedong-q38-lcfull-');marker=work/(tag+'.code-path.txt')
    if marker.exists():
        code=Path(marker.read_text().strip()).resolve()
        assert code.parent==Path('/dev/shm') and code.name.startswith('zedong-q38-lcfull-code-')
        checked(['tar','-czf',d/'runtime-code.tar.gz','-C',code,'.'])
        shutil.rmtree(code)

def stop_master(name):
    info=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
    if info.returncode:return
    assert json.loads(info.stdout)[0]['Config']['Labels']['scnet.role']==ROLE
    checked(['docker','stop','-t','10',name]);checked(['docker','rm',name])
