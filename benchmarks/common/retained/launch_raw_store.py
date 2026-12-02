"""Canonical store RAW launcher. No LC or added model/operator tuning."""
from pathlib import Path
import argparse,json,os,subprocess,hashlib
P=argparse.ArgumentParser();P.add_argument('work');P.add_argument('tier',choices=['ssd','cpu']);P.add_argument('--concurrency',type=int,required=True);P.add_argument('--tag',required=True);P.add_argument('--plan',action='store_true')
P.add_argument('--tp',type=int,choices=(4,8),default=4)
P.add_argument('--length',type=int,choices=(65536,131072),default=65536)
P.add_argument('--graph',choices=('decode','none'),default='decode')
P.add_argument('--host',choices=('10.6.14.38','10.6.14.39'),default='10.6.14.38')
a=P.parse_args();w=Path(a.work).resolve();bridge=w/'raw_compat'
if a.tp==4 and (a.length!=65536 or a.graph!='decode'):
    P.error('The frozen TP4 Store baseline requires 64K history and Decode graph')
cards=tuple(range(4,8) if a.tp==4 else range(8))
visible=','.join(map(str,range(a.tp)))
manifest=json.loads((bridge/'MANIFEST.json').read_text())
for rel,sha in manifest['files'].items():assert hashlib.sha256((bridge/rel).read_bytes()).hexdigest()==sha
image='sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5'
model='/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp'
name='zedong-q38-lcfull-'+a.tag
# Native QSA shadow remains enabled if the image chooses it. Charge its bytes.
states=112;budget=12<<30;reserve=512<<20;per_token=6144+768+12*(256+4)//8
state_bytes=28864512 if a.tp==4 else 14432256+184336
tokens=((budget-(states+1)*state_bytes-reserve)//per_token//64-1)*64
cap=min(a.concurrency,12,tokens//(a.length+500+16+64));assert cap>=1
bs=[x for x in (1,2,4,8,12) if x<=cap]
if bs[-1]!=cap:bs.append(cap)
mounts=[]
pkg='/usr/local/lib/python3.10/dist-packages/sglang/srt/mem_cache'
for rel,dest in [('registry.py','registry.py'),('mamba_component.py','unified_cache/components/mamba_component.py'),('unified_cache_linker.py','unified_cache/unified_cache_linker.py')]:mounts+=['-v',f'{bridge/rel}:{pkg}/{dest}:ro']
env={'ROCR_VISIBLE_DEVICES':','.join(map(str,cards)),'HIP_VISIBLE_DEVICES':visible,'CUDA_VISIBLE_DEVICES':visible,
 'SGLANG_HOST_IP':a.host,'NCCL_SOCKET_IFNAME':'eno1','NO_PROXY':'127.0.0.1,localhost',
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'4','PYTHONUNBUFFERED':'1',
 'SGLANG_W4A8_TPMOE_BACKEND':'aiter','PYTHONPATH':'/raw-compat','RAW_STORE_HOST':a.host,'RAW_STORE_TIER':a.tier,
 'KVSERVE_QWEN38_NAMESPACE':'1'}
if a.tier=='ssd':
    if a.tp==8:
        env.update(RAW_STORE_OWNER_BASE='28160', RAW_STORE_HCAS='shca_0,shca_0,shca_1,shca_1,shca_2,shca_2,shca_3,shca_3')
    volume='zedong-q38-lcfull-'+a.tag+'-ssd'
    if not a.plan:
        subprocess.run(['docker','volume','create','--label','scnet.role=kvserve-unified-20261126','--label','scnet.job='+os.environ['SLURM_JOB_ID'],volume],check=True)
        (w/(a.tag+'.volume')).write_text(volume)
        info=json.loads(subprocess.check_output(['docker','volume','inspect',volume]))[0]
        assert info['Mountpoint'].startswith('/data/docker/volumes/zedong-q38-lcfull-')
        # The Docker private leaf is not traversable by this user. Its parent
        # mount is the same NVMe filesystem, and the Docker-returned volume
        # path above is checked separately without reading private contents.
        fs=subprocess.check_output(['findmnt','-T','/data/docker'],text=True);assert 'nvme' in fs and 'xfs' in fs
        (w/'ssd-filesystem.txt').write_text(fs)
    mounts+=['-v',volume+':/localssd']
    env.update(MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES='137438953472',MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE='137438953472',MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES='268435456',MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT='1',MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS='1',MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES='134217728',MOONCAKE_OFFLOAD_USE_URING='1')
cmd=['docker','run','--detach','--init','--pull=never','--name',name,'--network','host','--shm-size=8g',
 '--label','scnet.job='+os.environ['SLURM_JOB_ID'],'--label','scnet.role=kvserve-unified-20261126','--memory=360g','--memory-swap=360g',
 '--group-add','video','--cap-add','IPC_LOCK','--ulimit','memlock=-1:-1','--ulimit','stack=67108864',
 '--device','/dev/kfd','--device','/dev/mkfd','--device','/dev/dri','--device','/dev/infiniband','--security-opt','seccomp=unconfined',
 '-v','/opt/hyhal:/opt/hyhal:ro','-v','/usr/local/hyhal:/usr/local/hyhal:ro','-v',model+':/model:ro',
 '-v',str(bridge)+':/raw-compat:ro','-v',str(w/('control-'+a.tag))+':/control:ro',*mounts]
for k,v in env.items():cmd+=['-e',k+'='+v]
graph_args=(['--cuda-graph-backend-decode','breakable','--cuda-graph-max-bs-decode',str(cap),'--cuda-graph-bs-decode',*map(str,bs),'--disable-prefill-cuda-graph']
            if a.graph=='decode' else ['--disable-cuda-graph'])
cmd+=['--entrypoint','python3',image,'-u','-m','sglang.launch_server','--model-path','/model','--host','127.0.0.1','--port','18953','--trust-remote-code',
 '--quantization','slimquant_w4a8_marlin','--tp-size',str(a.tp),'--ep-size',str(a.tp),'--dp-size','1','--dtype','bfloat16','--attention-backend','fa3',
 '--mem-fraction-static','0.94','--max-total-tokens',str(tokens),'--max-mamba-cache-size',str(states),'--context-length',str(a.length+1024),
 '--chunked-prefill-size','8192','--max-prefill-tokens','8192','--max-running-requests',str(cap),'--random-seed','20261118','--page-size','64','--kv-cache-dtype','fp8_e5m2',
 *graph_args,
 '--skip-server-warmup','--ple-offload-embedding','--enable-cache-report','--enable-unified-cache-external-linker','--unified-cache-external-linker-backend','mooncake',
 '--enable-request-time-stats-logging','--decode-log-interval','1']
(w/'RAW_DOCKER_COMMAND.json').write_text(json.dumps(cmd,indent=2)+'\n')
(w/'RAW_BUDGET.json').write_text(json.dumps(dict(rank_hbm_budget=budget,cpu_rank_budget=(16<<30) if a.tier=='cpu' else None,tokens=tokens,mamba_slots=states,run_cap=cap,tp=a.tp,shadow_charged=True),indent=2)+'\n')
if a.plan:print(json.dumps(cmd));raise SystemExit(0)
before=subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showmemuse'],text=True)
import re
for card in cards:assert re.search(r'HCU\['+str(card)+r'\].*HCU memory use.*?:\s*0\s*$',before,re.M),before
assert subprocess.run(['docker','inspect',name],capture_output=True).returncode!=0
# Required platform checker stays active; named-volume names resolve from home.
subprocess.run(cmd,cwd=Path.home(),check=True)
