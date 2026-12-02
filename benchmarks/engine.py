#!/usr/bin/env python3
"""Unified, opt-in launch/benchmark interface. Default invocation prepares a plan."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'common'))
import runtime as rt

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=['pd','ssd_l3','hbm_cpu_offload'])
    p.add_argument('--length',type=int,help='Exact total input tokens for ordinary P/D; no cached prefix.')
    p.add_argument('--pd-codec',choices=['auto','release','fp8-v127'],default='auto',help='P/D LC packet format; RAW is unchanged.')
    p.add_argument('--pd-lc-prefix-reuse-verify',action='store_true',help='Diagnostic: reencode every reused prefix and compare exact bytes; not a performance mode.')
    p.add_argument('--pd-lc-submit',choices=['serial','bulk'],default='serial',help='LC frame submission; bulk is the tested batched codec path.')
    p.add_argument('--pd-lc-frame-pages',type=int,choices=[128,256,512],default=128,help='LC packet frame size; compare 256 and 512 for long inputs.')
    p.add_argument('--pd-lc-early-prefix',action='store_true',help='Experimental early prefix send; not recommended by the current results.')
    p.add_argument('--pd-chunk-size',type=int,help='Prefill scheduling chunk, a multiple of 256; -1 disables chunking.')
    p.add_argument('--pd-max-prefill-tokens',type=int,help='Prefill batch token budget, independent of input length.')
    p.add_argument('--pd-context-length',type=int,help='Optional model context capacity; default input plus output margin.')
    p.add_argument('--arm',type=rt.normalize_arm,choices=rt.BENCHMARK_ARMS,default='kvserve',help='Benchmark arm: KVServe (default) or the supported RAW P/D preset.')
    p.add_argument('--pd-coalesced',action='store_true',
                   help='P/D shared-prefix case: 128 uncached tokens, total length 32K/48K/64K.')
    p.add_argument('--concurrency',type=int)
    p.add_argument('--rounds',type=int)
    p.add_argument('--requests',type=int)
    p.add_argument('--output',type=int)
    p.add_argument('--cpu-gib',type=int)
    p.add_argument('--graph',choices=['both','decode','none'],default='decode')
    p.add_argument('--tp', '--pd-tp', dest='pd_tp', type=int, choices=(2, 8), default=2)
    p.add_argument('--store-tp', type=int, choices=(4,8), default=4, help=argparse.SUPPRESS)
    p.add_argument('--pd-ib', type=rt.parse_ib_devices, default='shca_0')
    p.add_argument('--pd-warmups', type=int, choices=range(9), default=3)
    p.add_argument('--pd-prefix',action='store_true',help='P/D: cache long history on Prefill, append500; Decode cache remains disabled.')
    p.add_argument('--smoke',action='store_true',help='Small functional validation, never a formal performance result.')
    p.add_argument('--force-cpu-restore',action='store_true',help='Smoke only: flush active HBM after preparing history, preserving CPU cache.')
    p.add_argument('--prefill-buckets')
    p.add_argument('--job-id',default=os.environ.get('SLURM_JOB_ID'))
    p.add_argument('--node',default='f14r2n18');p.add_argument('--decode-node',default='f14r2n19')
    p.add_argument('--cards',default='4,5,6,7');p.add_argument('--decode-cards',default='0,1')
    p.add_argument('--prefill-numa');p.add_argument('--decode-numa')
    p.add_argument('--prefill-ip',default='12.6.14.38');p.add_argument('--decode-ip',default='12.6.14.39')
    p.add_argument('--store-ip',default='10.6.14.38')
    p.add_argument('--port',type=int,default=18978)
    p.add_argument('--model',default=rt.MODEL)
    p.add_argument('--tag',default='ku-'+time.strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--workdir',required=True)
    p.add_argument('--execute',action='store_true',help='Actually start models and benchmark; otherwise materialize and print PLAN.json only.')
    p.add_argument('--on-node',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.pd_tp == 8 and (a.scene != 'pd' or not a.pd_coalesced or a.pd_codec != 'fp8-v127'):
        p.error('TP8 requires the matched P/D preset; use benchmarks/pd/run.sh --tp 8')
    if a.pd_codec=='auto':a.pd_codec='release' if a.pd_prefix or a.pd_coalesced else 'fp8-v127'
    if a.arm=='raw' and a.scene!='pd':p.error('raw is only exposed for the P/D comparison')
    if (a.pd_lc_submit!='serial' or a.pd_lc_frame_pages!=128 or a.pd_lc_early_prefix) and not (a.scene=='pd' and a.arm=='kvserve' and a.pd_coalesced and a.pd_codec=='fp8-v127'):
        p.error('LC submission controls require pd --pd-coalesced --pd-codec fp8-v127 --arm kvserve')
    if a.pd_coalesced and (a.scene!='pd' or a.pd_prefix):p.error('pd-coalesced is a separate P/D preset')
    if a.scene=='pd' and a.cards=='4,5,6,7':a.cards='6,7'
    if a.scene=='pd':
        try:
            rt.validate_ib_gpu_map(a.pd_ib, a.pd_tp)
        except ValueError as exc:
            p.error(str(exc))
        a.prefill_numa=a.prefill_numa or ('6,5' if a.cards=='6,7' else None)
        a.decode_numa=a.decode_numa or ('0,3' if a.decode_cards=='0,1' else None)
        if not a.prefill_numa or not a.decode_numa:p.error('Changed P/D cards require explicit --prefill-numa / --decode-numa mappings')
    a.length=a.length or (32768 if a.pd_coalesced else 4096 if a.scene=='pd' else 65536 if a.scene=='ssd_l3' else 131072)
    a.concurrency=a.concurrency or (20 if a.scene=='pd' else 8)
    a.rounds=a.rounds or (4 if a.pd_coalesced else 3 if a.scene=='pd' else 4 if a.scene=='ssd_l3' else 1)
    a.output=a.output or (1 if a.pd_coalesced else 8 if a.scene=='pd' else 16)
    a.requests=a.requests or (a.concurrency if a.smoke or a.pd_prefix else 20)
    if a.pd_prefix and (a.scene!='pd' or a.length not in (32768,65536,131072,262144) or a.requests!=a.concurrency or a.concurrency>16 or a.output!=16):p.error('pd-prefix requires P/D, long stored input, requests=concurrency<=16, output16')
    if a.pd_coalesced and (a.length not in (32768,49152,65536) or (a.pd_tp == 2 and a.concurrency != 20) or a.requests!=a.concurrency or a.output not in (1,4)):
        p.error('pd-coalesced requires length 32768/49152/65536, requests=concurrency and output 1 (benchmark) or 4 (Graph check)')
    if not 1<=a.rounds<=4:p.error('rounds must be 1..4')
    pd_limit = 64 if a.scene == 'pd' and a.pd_tp == 8 else 20
    if not 1<=a.requests<=pd_limit:p.error(f'requests must be 1..{pd_limit}')
    if a.cpu_gib is not None and a.cpu_gib<=0:p.error('cpu-gib must be positive')
    if a.force_cpu_restore and not (a.smoke and a.scene=='hbm_cpu_offload'):p.error('force-cpu-restore requires CPU offload smoke mode')
    if a.scene=='pd':
        if a.length<=0 or a.output<=0:p.error('input length and output tokens must be positive')
        a.pd_context_length=a.pd_context_length or ((a.length+max(1024,a.output)+255)//256*256)
        if a.pd_context_length<a.length+a.output:p.error('context must hold the entire input and output')
        a.pd_chunk_size=a.pd_chunk_size if a.pd_chunk_size is not None else (8192 if a.length>20480 else -1)
        if a.pd_chunk_size!=-1 and (a.pd_chunk_size<=0 or a.pd_chunk_size%256):p.error('pd-chunk-size must be -1 or a positive multiple of 256')
        a.pd_max_prefill_tokens=a.pd_max_prefill_tokens or max(32768,a.pd_chunk_size)
        if a.pd_max_prefill_tokens<=0 or (a.pd_chunk_size>0 and a.pd_max_prefill_tokens<a.pd_chunk_size):p.error('Prefill budget must cover one chunk')
        # Capacity errors must name the model/config, not silently truncate input.
        config=Path(a.model)/'config.json'
        if config.is_file():
            cfg=json.loads(config.read_text());cfg=cfg.get('text_config',cfg)
            limit=cfg.get('max_position_embeddings')
            if isinstance(limit,int) and a.pd_context_length>limit:
                p.error(f'requested context {a.pd_context_length} exceeds model max_position_embeddings={limit}')
        if a.arm=='kvserve' and a.pd_codec=='fp8-v127' and (a.pd_prefix or a.length%256):
            p.error('fp8-v127 requires complete 256-token groups; use --pd-codec release for long-history or tail experiments')
    if not 1<=a.concurrency<=pd_limit:p.error(f'concurrency must be 1..{pd_limit}')
    if a.scene!='pd' and ((a.concurrency not in ((1,2,4,8,16) if a.smoke else (8,16))) or a.output!=16):p.error('Store requires output16 and concurrency8/16 (smoke:1/2/4/8/16)')
    if a.scene!='pd' and a.length not in (32768,65536,131072,262144):p.error('Unsupported stored input length')
    for cards,count in [(a.cards,a.pd_tp if a.scene=='pd' else a.store_tp)]+([(a.decode_cards,a.pd_tp)] if a.scene=='pd' else []):
        try:values=[int(x) for x in cards.split(',')]
        except ValueError:p.error('cards must be comma-separated integers')
        if len(values)!=count or len(set(values))!=count or any(v not in range(8) for v in values):p.error('Invalid card topology')
    return a

def srun(a,node,cmd):return ['srun','--jobid='+a.job_id,'--overlap','--exact','--cpu-bind=none','--input=none','-N1','-n1','-c8','-w',node,*map(str,cmd)]

def execute_store(a,work,plan):
    env=rt.environment(plan);env['KVSERVE_RELEASE_COMMON']=str(rt.ROOT/'benchmarks/common')
    store_profile = 'composed' if a.arm == 'kvserve' else a.arm
    model='zedong-q38-lcfull-'+a.tag;master='kvserve-unified-master-'+a.tag
    for name in (model,master):
        if subprocess.run(['docker','inspect',name],capture_output=True).returncode==0:raise RuntimeError('Container name already exists: '+name)
    control=work/('control-'+a.tag);control.mkdir(exist_ok=False)
    if a.scene=='ssd_l3':(control/'seal-native-ssd').touch()
    try:
        if a.scene=='ssd_l3':
            rt.checked(['bash',rt.ROOT/'benchmarks/common/start_master.sh',master],env=env)
        rt.checked(plan['commands']['server'],env=env,cwd=work)
        rt.ready(model,a.port)
        cmd=['python3','-u',work/'bench_long.py','--scene','ssd' if a.scene=='ssd_l3' else 'hbm','--arm',store_profile,'--length',a.length,'--concurrency',a.concurrency,'--rounds',a.rounds,'--tag',a.tag]
        if a.rounds!=4 or a.smoke:cmd.append('--pilot')
        if a.force_cpu_restore:cmd.append('--force-cpu-restore')
        with (work/'client.log').open('x') as f:rt.checked(cmd,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT)
    finally:
        rt.collect(work,model,a.store_tp)
        if a.scene=='ssd_l3':rt.stop_master(master)
        vol=work/(a.tag+'.volume')
        if vol.exists():
            name=vol.read_text().strip();info=rt.read_json_command(['docker','volume','inspect',name])[0]
            assert info['Labels']['scnet.role']==rt.ROLE
            rt.checked(['docker','volume','rm',name])
    rt.checked(['python3',rt.ROOT/'benchmarks/common/analyze.py',work])

def execute_pd(a,work,plan):
    env=rt.environment(plan);profile=env['QWEN_BENCH_PROFILE'];procs=[];opened=[]
    for role,node in [('prefill',a.node),('decode',a.decode_node),('client',a.node)]:
        name='kvserve-unified-'+a.tag+'-'+role
        if subprocess.run(srun(a,node,['docker','inspect',name]),capture_output=True).returncode==0:raise RuntimeError('Container name already exists: '+name)
    try:
        for role,node in [('prefill',a.node),('decode',a.decode_node)]:
            e=dict(env,KVSERVE_PD_ROLE=role,KVSERVE_PD_NUMA=a.prefill_numa if role=='prefill' else a.decode_numa)
            f=(work/(role+'-srun.log')).open('x');opened.append(f)
            procs.append(subprocess.Popen(srun(a,node,['bash',work/'worker.sh',work,profile]),env=e,stdout=f,stderr=subprocess.STDOUT))
        # The original client performs endpoint readiness checks before requests.
        client=['docker','run','--rm','--pull=never','--name','kvserve-unified-'+a.tag+'-client','--label','scnet.role='+rt.ROLE,'--network','host','-v',str(work)+':/capture:ro','-v',a.model+':/model:ro']
        for k,v in env.items():
            if k.startswith(('KVSERVE_PD_','QWEN_TUNE_LENGTHS','QWEN_BENCH_PROFILE')):client+=['-e',k+'='+v]
        client+=['--entrypoint','python3',rt.IMAGE,'-u','/capture/hotpot-client.py']
        with (work/'client.log').open('x') as f:
            client_proc=subprocess.Popen(srun(a,a.node,client),env=env,stdout=f,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+3600
            try:
                while client_proc.poll() is None:
                    if any(worker.poll() is not None for worker in procs):raise RuntimeError('P/D worker exited before client completion; inspect role logs')
                    if time.monotonic()>deadline:raise TimeoutError('P/D client exceeded one-hour run bound')
                    time.sleep(2)
                if client_proc.returncode:raise subprocess.CalledProcessError(client_proc.returncode,client)
            finally:
                if client_proc.poll() is None:client_proc.terminate()
    finally:
        for role,node in [('prefill',a.node),('decode',a.decode_node),('client',a.node)]:
            name='kvserve-unified-'+a.tag+'-'+role
            script=rt.ROOT/'benchmarks/common/collect_pd.py'
            subprocess.run(srun(a,node,['python3',script,work,name]),env=env,check=False)
        for p in procs:
            try:p.wait(timeout=40)
            except subprocess.TimeoutExpired:p.terminate()
        for f in opened:f.close()
    rt.checked(['python3',rt.ROOT/'benchmarks/common/analyze.py',work])

def main(a=None):
    a=a if a is not None else parse()
    if a.arm=='raw':raise SystemExit('Retired RAW entry: use benchmarks/run.py or the three scene run.sh scripts; no fallback to optimized RAW.')
    if a.execute and not a.job_id:raise SystemExit('--job-id or SLURM_JOB_ID is required for execution')
    if a.execute and a.scene!='pd' and not a.on_node:
        argv=sys.argv[1:]+['--on-node']
        os.execvp('srun',srun(a,a.node,['python3',Path(__file__).resolve(),*argv]))
    # A missing job is harmless for offline planning and is visible in the plan.
    a.job_id=a.job_id or 'SET_JOB_ID'
    work,plan=rt.prepare(a)
    if a.scene!='pd':
        from case import prepare_store_runtime
        prepare_store_runtime(work, plan, window=0)
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if not a.execute:return
    try:
        if a.scene=='pd':execute_pd(a,work,plan)
        else:execute_store(a,work,plan)
        rt.write(work/'RUN_EXIT.json',dict(success=True,accuracy_verified=False))
    except BaseException:
        rt.write(work/'RUN_EXIT.json',dict(success=False,error=traceback.format_exc()));raise

if __name__=='__main__':main()
