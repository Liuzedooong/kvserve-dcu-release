"""One independent long-prefix case: identical tokens, fixed 500 new input tokens, natural HBM LRU."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from statistics import mean,median
import argparse,gzip,json,time,hashlib,importlib.util,array,math,os,subprocess

R=Path.cwd()
spec=importlib.util.spec_from_file_location('native_client',R/'bench-full.py');client=importlib.util.module_from_spec(spec);spec.loader.exec_module(client)
def flush():
 with urlopen(Request(client.MODEL+'/flush_cache?timeout=180',b'{}',headers={'Content-Type':'application/json'}),timeout=200) as f:
  assert f.read().decode().startswith('Cache flushed.')
def ids_hash(ids):return hashlib.sha256(array.array('I',ids).tobytes()).hexdigest()
def quantile95(a):return sorted(a)[math.ceil(.95*len(a))-1]

def disk_io_snapshot(tag):
 from cross_runtime import disk_snapshot
 return disk_snapshot(tag)

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene',choices=['ssd','hbm'],required=True);p.add_argument('--arm',choices=['raw','int4','composed'],required=True)
 p.add_argument('--length',type=int,choices=[32768,65536,131072,262144],required=True);p.add_argument('--concurrency',type=int,required=True)
 p.add_argument('--force-cpu-restore',action='store_true');p.add_argument('--sessions',type=int);p.add_argument('--rounds',type=int,default=4);p.add_argument('--tag',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 sessions=a.sessions or a.concurrency
 assert not a.force_cpu_restore or (a.pilot and a.scene=='hbm' and os.environ.get('KVSERVE_CACHE_TIER')=='cpu')
 assert 1<=sessions<=16 and 1<=a.concurrency<=16 and 1<=a.rounds<=4
 if not a.pilot:assert sessions==a.concurrency and a.concurrency in [8,16] and a.rounds==4
 payload=gzip.decompress((R/'data/long-input-ids.json.gz').read_bytes());data=json.loads(payload)
 manifest=json.loads((R/'data/DATA_MANIFEST.json').read_text());assert hashlib.sha256(payload).hexdigest()==manifest['payload_sha256']
 rows=[];recipe=[]
 for turn in range(a.rounds+1):
  for i in range(sessions):
   prefix=data['prefixes'][i][:a.length]
   ids=prefix if turn==0 else prefix+data['suffixes'][str(a.length)][i][turn-1+int(os.environ.get('KVSERVE_CPU_SUFFIX_OFFSET','0'))]
   assert len(ids)==a.length+(500 if turn else 0)
   row=dict(input_ids=ids,input_tokens=len(ids),max_tokens=16,historical_prefix_tokens=a.length if turn else 0,
    request_id=f'{a.tag}:t{turn}:s{i}',request_index=turn,session_rank=i,cache_salt=f'long-prefix-{a.length}-session-{i}')
   rows.append(row);recipe.append(dict(turn=turn,session=i,input_tokens=len(ids),input_ids_le32_sha256=ids_hash(ids)))
 fingerprint=hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 out=R/('run-'+a.tag);out.mkdir(exist_ok=False)
 (out/'INPUT_MANIFEST.json').write_text(json.dumps(dict(data_sha256=manifest['payload_sha256'],recipe_sha256=fingerprint,recipe=recipe,scene=a.scene,arm=a.arm,length=a.length,logical_new_prefill=500,rounds=a.rounds,sessions=sessions,pilot=a.pilot),indent=2)+'\n')
 flush() # Fresh independent server per case; no HBM flush between warmup and measured rounds.
 measured=[];waves=[]
 with (out/'requests.jsonl').open('x',buffering=1) as records,ThreadPoolExecutor(max_workers=a.concurrency) as pool:
  warm=list(pool.map(lambda row:client.run_one(row,a.tag),rows[:sessions]))
  for q in warm:records.write(json.dumps(q)+'\n')
  print('WARM_DONE',sessions,'prefix',a.length,flush=True)
  if a.scene=='ssd' or a.force_cpu_restore:flush()
  wall_start=time.monotonic_ns()
  for turn in range(1,a.rounds+1):
   if turn>1 and (a.scene=='ssd' or a.force_cpu_restore):flush()
   io_before=disk_io_snapshot(a.tag)
   begin=time.monotonic_ns();part=list(pool.map(lambda row:client.run_one(row,a.tag),rows[turn*sessions:(turn+1)*sessions]));end=time.monotonic_ns()
   io_after=disk_io_snapshot(a.tag)
   for q in part:records.write(json.dumps(q)+'\n')
   measured.extend(part);wave=dict(turn=turn,count=len(part),wall_s=(end-begin)/1e9,ttft_mean_s=mean(q['ttft_s'] for q in part),ttft_p95_s=quantile95([q['ttft_s'] for q in part]),cached_tokens=sum(q['actual_cached_tokens'] for q in part))
   wave.update(tpot_mean_s=mean(q['tpot_s'] for q in part),tpot_p95_s=quantile95([q['tpot_s'] for q in part]))
   wave.update(disk_io_before=io_before,disk_io_after=io_after)
   waves.append(wave);print('WAVE_DONE',json.dumps(wave),flush=True)
  wall_end=time.monotonic_ns()
 experiment_wall=(wall_end-wall_start)/1e9
 wall=sum(w["wall_s"] for w in waves) # Exclude explicit cache-reset / disk-only preparation barriers.

 result=dict(tag=a.tag,scene=a.scene,arm=a.arm,prefix_tokens=a.length,new_prefill_tokens=500,count=len(measured),concurrency=a.concurrency,session_count=sessions,rounds=a.rounds,pilot=a.pilot,
  wall_start_ns=wall_start,wall_end_ns=wall_end,wall_s=wall,experiment_wall_s=experiment_wall,control_barrier_s=experiment_wall-wall,requests_per_s=len(measured)/wall,output_tokens_per_s=16*len(measured)/wall,
  output_tokens=16*len(measured),ttft_mean_s=mean(q['ttft_s'] for q in measured),ttft_p50_s=median(q['ttft_s'] for q in measured),ttft_p95_s=quantile95([q['ttft_s'] for q in measured]),
  jct_mean_s=mean(q['jct_s'] for q in measured),jct_p50_s=median(q['jct_s'] for q in measured),jct_p95_s=quantile95([q['jct_s'] for q in measured]),
  cached_tokens=sum(q['actual_cached_tokens'] for q in measured),external_reported_tokens=sum(q['external_reported_tokens'] for q in measured),
  prompt_min=min(q['input_tokens'] for q in measured),prompt_max=max(q['input_tokens'] for q in measured),recipe_sha256=fingerprint,data_sha256=manifest['payload_sha256'],
  forced_cpu_restore=a.force_cpu_restore,
  hbm_policy='SMOKE: clear active HBM, retain bounded CPU payloads' if a.force_cpu_restore else 'natural LRU; no flush between warmup and measurement or measured waves' if a.scene=='hbm' else 'actual local SSD recovery; flush active HBM before every measured wave',waves=waves)
 result.update(input_tokens=sum(q['input_tokens'] for q in measured),new_input_tokens=sum(q['input_tokens']-q['actual_cached_tokens'] for q in measured),
  tpot_mean_s=mean(q['tpot_s'] for q in measured),tpot_p50_s=median(q['tpot_s'] for q in measured),tpot_p95_s=quantile95([q['tpot_s'] for q in measured]),
  first_frame_tokens=sorted(set(q['first_frame_tokens'] for q in measured)),
  token_frame_counts=sorted(set(len(q['token_frames']) for q in measured)))
 result.update(input_tokens_per_s=result['input_tokens']/wall,new_input_tokens_per_s=result['new_input_tokens']/wall,
  continuous_input_tokens_per_s=result['input_tokens']/experiment_wall,continuous_new_input_tokens_per_s=result['new_input_tokens']/experiment_wall,
  continuous_output_tokens_per_s=result['output_tokens']/experiment_wall)
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('CASE_COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':main()
