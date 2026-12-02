"""Matched Store token trace through P/D: P caches history, D never caches it."""
import array,concurrent.futures,gzip,hashlib,json,os,statistics,time
from pathlib import Path
from threading import Lock
from client_qwen import PREFILL,DECODE,generate,stream,ready,request as api_request
ROOT=Path('/capture')
LENGTH=int(os.environ['KVSERVE_PREFIX_TOKENS']) if 'KVSERVE_PREFIX_TOKENS' in os.environ else int(os.environ['QWEN_TUNE_LENGTHS'])
C=int(os.environ['KVSERVE_PD_CONCURRENCY']);ROUNDS=int(os.environ['KVSERVE_PD_ROUNDS']);OUTPUT=int(os.environ['KVSERVE_PD_OUTPUT'])
LOCK=Lock()
def log(**q):
 with LOCK:print(json.dumps(q,ensure_ascii=False),flush=True)
def digest(ids):return hashlib.sha256(array.array('I',ids).tobytes()).hexdigest()
def run_one(http,ids,session,turn,room):
 warm=turn==0
 body=dict(input_ids=ids,cache_salt=f'flat-pd-prefix-{LENGTH}-session-{session}',
  rid=f'pd64-{room}',bootstrap_host=os.environ['KVSERVE_PD_PREFILL_IP'],
  bootstrap_port=int(os.environ['KVSERVE_PD_BOOTSTRAP_PORT']),bootstrap_room=room,
  sampling_params=dict(temperature=0,max_new_tokens=OUTPUT,ignore_eos=True))
 start=time.perf_counter_ns()
 fp=http.submit(generate,PREFILL,body);fd=http.submit(stream,body)
 result,first,last,count=fd.result();pr=fp.result();end=time.perf_counter_ns()
 meta=result['meta_info'];pm=pr.get('meta_info',{})
 if count!=OUTPUT or len(result.get('output_ids',[]))!=OUTPUT or meta['prompt_tokens']!=len(ids) or 'error' in pr:
  raise RuntimeError((pr,result))
 if (meta.get('finish_reason') or {}).get('type')=='abort':raise RuntimeError(result)
 cached=int(pm.get('cached_tokens',0));dcached=int(meta.get('cached_tokens',0))
 # Preserve actual cache misses in the results; a prefix-hit assertion is in qualification.
 q=dict(event='request',warmup=warm,id=session,round=turn,room=room,
  input_tokens=len(ids),historical_prefix_tokens=0 if warm else LENGTH,new_input_tokens=0 if warm else 500,
  output_tokens=count,output_ids=result['output_ids'],input_sha256=digest(ids),
  prefill_cached_tokens=cached,decode_cached_tokens=dcached,prefill_meta=pm,
  client_token_times=result['client_token_times'],submit_ns=start,first_ns=first,last_ns=last,
  ttft_ms=(first-start)/1e6,tpot_ms=(last-first)/max(1,count-1)/1e6,request_ms=(end-start)/1e6,
  spec_verify_ct=meta.get('spec_verify_ct',0))
 log(**q);return q
def main():
 payload=gzip.decompress((ROOT/'data/long-input-ids.json.gz').read_bytes());data=json.loads(payload)
 manifest=json.loads((ROOT/'data/DATA_MANIFEST.json').read_text())
 assert hashlib.sha256(payload).hexdigest()==manifest['payload_sha256']
 assert 1<=C<=16 and 1<=ROUNDS<=4
 rows=[];recipe=[]
 for turn in range(ROUNDS+1):
  wave=[]
  for i in range(C):
   ids=data['prefixes'][i][:LENGTH]
   if turn:ids=ids+data['suffixes'][str(LENGTH)][i][turn-1]
   assert len(ids)==LENGTH+(500 if turn else 0)
   wave.append((i,ids));recipe.append(dict(turn=turn,session=i,input_tokens=len(ids),input_ids_le32_sha256=digest(ids)))
  rows.append(wave)
 log(event='prompt_fingerprint',input_length=LENGTH,new_input=500,requests=C,recipe=recipe,
  digest=hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':')).encode()).hexdigest(),data_sha256=manifest['payload_sha256'])
 ready((PREFILL,DECODE),timeout=1800)
 for base in (PREFILL,DECODE):
  with api_request(base,'/flush_cache',{},timeout=240) as f:
   assert f.read().decode().startswith('Cache flushed.')
 log(event='healthy',length=LENGTH,new_input=500,prefill_prefix_cache=True,decode_prefix_cache=False)
 stride=1<<22;base=(time.time_ns()//10000*4096)//stride*stride
 with concurrent.futures.ThreadPoolExecutor(max_workers=2*C) as http,concurrent.futures.ThreadPoolExecutor(max_workers=C) as clients:
  for turn,wave in enumerate(rows):
   started=time.perf_counter()
   jobs=[clients.submit(run_one,http,ids,i,turn,base+(turn+1)*stride+(i+1)*2048+382) for i,ids in wave]
   qs=[f.result() for f in jobs];elapsed=time.perf_counter()-started
   log(event='summary',index=turn,warmup=turn==0,concurrency=C,input_length=LENGTH+(500 if turn else 0),
    rooms=[q['room'] for q in qs],requests=len(qs),output_tokens=len(qs)*OUTPUT,jct_s=elapsed,
    output_tok_s=len(qs)*OUTPUT/elapsed,prefill_cached_tokens=sum(q['prefill_cached_tokens'] for q in qs),
    ttft_p50_ms=statistics.median(q['ttft_ms'] for q in qs),tpot_p50_ms=statistics.median(q['tpot_ms'] for q in qs))
if __name__=='__main__':main()
