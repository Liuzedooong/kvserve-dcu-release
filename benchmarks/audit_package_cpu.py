"""CPU-only materialization audit on allocated nodes. No models or GPU tests."""
from pathlib import Path
import json, os, shutil, subprocess, sys, time

R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'benchmarks/common'))
import runtime as rt
ROOT=Path('/dev/shm/kvcompare-package-audit-'+time.strftime('%Y%m%d-%H%M%S'))
ROOT.mkdir(exist_ok=False)
checks={}
subprocess.run(['python3',R/'benchmarks/verify_package.py'],check=True)
checks['all_package_hashes']=True
subprocess.run(['python3',R/'benchmarks/common/retained/check_ingress100.py'],check=True)
checks['ingress_logic_checks']=9
for scene in ('pd','ssd_l3','hbm_cpu_offload'):
 subprocess.run(['bash','-n',R/'benchmarks'/scene/'run.sh'],check=True)
 subprocess.run(['bash',R/'benchmarks'/scene/'run.sh','--compare','--help'],check=True,stdout=subprocess.DEVNULL)
 subprocess.run(['bash',R/'benchmarks'/scene/'run.sh','--compare','--job-id',os.environ['SLURM_JOB_ID'],
    '--tag','audit','--workdir',ROOT/('plan-'+scene)],check=True)
subprocess.run(['bash',R/'benchmarks/pd/run.sh','--tp','8','--job-id',os.environ['SLURM_JOB_ID'],
    '--tag','audit-tp8','--workdir',ROOT/'plan-pd-tp8'],check=True)
for scene in ('ssd_l3','hbm_cpu_offload'):
 subprocess.run(['bash',R/'benchmarks'/scene/'run.sh','--tp','8','--job-id',os.environ['SLURM_JOB_ID'],
    '--tag','audit-tp8','--workdir',ROOT/('plan-tp8-'+scene)],check=True)
checks['three_script_plans']=True
allcases=[]
for scene in ('pd','ssd_l3','hbm_cpu_offload'):
 allcases+=rt.read(ROOT/('plan-'+scene)/'PLAN.json')['cases']
allcases+=rt.read(ROOT/'plan-pd-tp8'/'PLAN.json')['cases']
for scene in ('ssd_l3','hbm_cpu_offload'):
 allcases+=rt.read(ROOT/('plan-tp8-'+scene)/'PLAN.json')['cases']
for c in allcases:
 # These are fresh disposable audit directories, never historical run folders.
 cmd=['python3',R/'benchmarks/common/case.py','--config-json',json.dumps(c,separators=(',',':')),'--materialize-only']
 with (ROOT/(c['tag']+'.log')).open('w') as log:
  subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
 w=Path(c['workdir'])
 if c['scene']=='pd':
  subprocess.run(['bash','-n',w/'worker.sh'],check=True)
  if c.get('pd_tp')==8:
   plan=rt.read(w/'PLAN.json')
   assert (c['length'],c['concurrency'],c['output'],c['rounds'],c['pd_warmups'],c['graph'])==(32768,40,4,4,6,'none')
   for role in ('prefill','decode'):
    env=rt.environment(plan)
    env.update(KVSERVE_PLAN_ONLY='1',KVSERVE_PD_ROLE=role,KVSERVE_PD_NUMA=c[role+'_numa'])
    native=json.loads(subprocess.check_output(['bash',w/'worker.sh',w,env['QWEN_BENCH_PROFILE']],env=env,text=True))
    for arg,expected in [('--tp-size','8'),('--ep-size','8'),('--max-running-requests','40'),('--disaggregation-ib-device',c['pd_ib'])]:
     assert native[native.index(arg)+1]==expected,(arg,native)
    assert '--disable-prefill-cuda-graph' in native and '--disable-decode-cuda-graph' in native
    assert env['KVSERVE_PD_WARMUP_ROUNDS']=='6'
  if c['arm']=='raw':
   plan=rt.read(w/'PLAN.json')
   for role in ('prefill','decode'):
    env=rt.environment(plan)
    env.update(KVSERVE_PLAN_ONLY='1',KVSERVE_PD_ROLE=role,
      KVSERVE_PD_NUMA=c['prefill_numa'] if role=='prefill' else c['decode_numa'])
    native=json.loads(subprocess.check_output(['bash',w/'worker.sh',w,'compat'],env=env,text=True))
    mounts=[native[i+1] for i,x in enumerate(native[:-1]) if x=='-v' and '/dist-packages/' in native[i+1]]
    assert len(mounts)==6 and all('/raw-compat/' in x for x in mounts)
    envs=[native[i+1] for i,x in enumerate(native[:-1]) if x=='-e']
    bad=('QWEN_','KVSERVE_','SGLANG_USE_','SGLANG_FORCE_')
    assert not any(x.startswith(bad) for x in envs),envs
 else:
  if c['arm']=='raw':
   native=rt.read(w/'RAW_DOCKER_COMMAND.json')
   mounts=[native[i+1] for i,x in enumerate(native[:-1]) if x=='-v' and '/dist-packages/' in native[i+1]]
   assert len(mounts)==3
   assert not any('models/qwen' in x or 'scheduler.py:' in x or 'graph_backend.py:' in x for x in mounts)
   envs=[native[i+1] for i,x in enumerate(native[:-1]) if x=='-e']
   assert not any(x.startswith(('QWEN_','SGLANG_USE_','SGLANG_FORCE_','GPU_MAX_HW_QUEUES=')) for x in envs)
   assert native[native.index('--context-length')+1]==str(c['length']+1024)
   assert native[native.index('--tp-size')+1]==native[native.index('--ep-size')+1]==str(c.get('store_tp',4))
   if c.get('store_tp')==8 and c['scene']=='ssd_l3':
    assert 'RAW_STORE_OWNER_BASE=28160' in envs and 'RAW_STORE_HCAS=shca_0,shca_0,shca_1,shca_1,shca_2,shca_2,shca_3,shca_3' in envs
   assert '--disable-prefill-cuda-graph' in native and '--cuda-graph-backend-decode' in native
  else:
   subprocess.run(['bash','-n',w/'start.sh'],check=True)
   subprocess.run(['python3',w/'build_receipt.py','verify'],check=True)
   assert rt.read(w/'LC_BURST_COMPAT.json')['window_ms']==c['lc_ingress_ms']
   assert f'KVSERVE_LC_INGRESS_WAIT_MS={c["lc_ingress_ms"]}' in (w/'start.sh').read_text()
   assert rt.read(w/'LC_PLE_COMPAT.json')['lossless']
   if c.get('store_tp')==8:
    plan=rt.read(w/'PLAN.json')
    env=rt.environment(plan)
    env['KVSERVE_PLAN_ONLY']='1'
    output=subprocess.check_output(plan['commands']['server'],env=env,text=True)
    native=json.loads(output.strip().splitlines()[-1])
    assert native[native.index('--context-length')+1]==str(c['length']+1024)
    assert native[native.index('--tp-size')+1]==native[native.index('--ep-size')+1]=='8'
    assert 'KVSERVE_MC_OWNER_BASE=28160' in native
    assert 'KVSERVE_MC_HCAS=shca_0,shca_0,shca_1,shca_1,shca_2,shca_2,shca_3,shca_3' in native
    assert ('KVSERVE_CACHE_TIER=ssd' if c['scene']=='ssd_l3' else 'KVSERVE_CACHE_TIER=cpu') in native
    assert any(str(arg).endswith(':/localssd') for arg in native)==(c['scene']=='ssd_l3')
    code=Path((w/(c['tag']+'.code-path.txt')).read_text().strip()).resolve()
    assert code.parent==Path('/dev/shm') and code.name.startswith('zedong-q38-lcfull-code-')
    shutil.rmtree(code)
 checks[c['tag']]=True
receipt=dict(passed=True,gpu_benchmark_started=False,model_container_started=False,
  node=os.uname().nodename,checks=checks,materialized_cases=len(allcases),audit_output=str(ROOT),
  note='Plan, source/binary/hash, RAW Docker command and shell checks only; not new end-to-end performance evidence.')
rt.write(ROOT/'VALIDATION.json',receipt)
print('PACKAGE_AUDIT_RESULT '+json.dumps(receipt),flush=True)
