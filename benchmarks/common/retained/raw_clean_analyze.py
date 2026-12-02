from pathlib import Path
import sys,json,re,statistics,math,collections
w=Path(sys.argv[1]);p=json.loads((w/'PLAN.json').read_text());events=[json.loads(x) for x in (w/'client.log').read_text().splitlines() if x.startswith('{')]
length=p['length'];prefix=length-128;tp=p.get('pd_tp',2);count=p['rounds']*p['requests_per_round']
qs=[x for x in events if x.get('event')=='request' and not x.get('warmup')];waves=[x for x in events if x.get('event')=='summary' and not x.get('warmup')]
checks={};checks['request_count']=len(qs)==count and len(waves)==p['rounds']
checks['token_counts']=all(x['input_tokens']==length and x['output_tokens']==len(x['output_ids'])==p['output'] and x['spec_verify_ct']==0 for x in qs)
checks['prefix_hit']=all(x['prefill_cached_tokens']==prefix for x in qs)
# A P/D response may report inherited Prefill cache counts; prove D's radix setting separately.
rooms={str(x['room']) for x in qs};log=(w/'fp8-qsa-raw-prefill.log').read_text(errors='replace')
state=collections.defaultdict(collections.Counter);mamba={}
for room,rank,kind,slots,n,status in re.findall(r'RAW_COMPAT_STATE room=(\d+) rank=(\d+) kind=(\S+) slots=(\d+) bytes=(\d+) status=(\d+)',log):
 if room in rooms:state[room,int(rank)][kind]+=int(n);assert status=='0'
for room,rank,n,status in re.findall(r'RAW_COMPAT_MAMBA room=(\d+) rank=(\d+) bytes=(\d+) status=(\d+)',log):
 if room in rooms:mamba[room,int(rank)]=int(n);assert status=='0'
checks['registered_12_attention_layers']=len(re.findall(r'RAW_COMPAT_REGISTER main_buffers=24 qsa_layers=12',log))>=tp
checks['QSA_PLE_each_request_rank']=all(all(state[x['room'].__str__(),rank][k]>0 for k in ('qwen_ple','qwen_qsa_ring','qwen_qsa_pages')) for x in qs for rank in range(tp))
checks['GDN_each_request_rank']=len(mamba)==tp*count and min(mamba.values(),default=0)>0
checks['QSA_all_pages']=all(state[str(x['room']),rank]['qwen_qsa_pages']==(length//64)*49152 for x in qs for rank in range(tp))
actual={};containers={}
for role in ('prefill','decode'):
 d=w/('evidence-kvserve-unified-'+w.name+'-'+role);ci=json.loads((d/'container.json').read_text())[0];containers[role]=ci
 model=(d/'model.log').read_text(errors='replace')
 flags=re.findall(('Decode' if role=='decode' else 'Prefill')+r' batch[^\n]*cuda graph: (True|False)',model)
 actual[role]=dict(flags=collections.Counter(flags),observed_true='True' in flags)
 checks[role+'_actual_graph']=bool(flags) and set(flags)==({'True'} if p['graph_requested'][role] else {'False'})
 mounts=[x for x in ci['Mounts'] if x['Destination'].startswith('/usr/local/lib/python3.10/dist-packages/')]
 expected={('/usr/local/lib/python3.10/dist-packages/sglang/'+name) for name in p['correctness_only_manifest']['files'] if name.startswith('srt/')}
 checks[role+'_only_compat_mounts']=len(mounts)==6 and {x['Destination'] for x in mounts}==expected and all(x['Source'].startswith(p['workdir']+'/raw-compat/') for x in mounts)
 if role=='decode':checks['D_radix_cache_disabled']='--disable-radix-cache' in ci['Config']['Cmd']
 control=[x for x in ci['Config']['Env'] if x.startswith(('QWEN_','KVSERVE_','SGLANG_USE_','SGLANG_FORCE_','SGLANG_W4A8_','W8A8_SUPPORT_METHODS='))]
 expected_env=dict(x.split('=',1) for x in p['vendor_image_control_env']);expected_env.update(p['required_vendor_backend_override'])
 checks[role+'_no_custom_tuning_env']=dict(x.split('=',1) for x in control)==expected_env
 api=[]
for rank,n,start,end,status in re.findall(r'RAW_API rank=(\d+) bytes=(\d+) start_ns=(\d+) end_ns=(\d+) status=(\d+)',log):
 if any(min(x['submit_ns'] for x in qs if x['round']==wave['round'])<=int(start)<=min(x['submit_ns'] for x in qs if x['round']==wave['round'])+int(wave['jct_s']*1e9) for wave in waves):
  api.append((int(start),int(end),int(n)));assert status=='0'
end=0;union=0
for start,stop,n in sorted(api):union+=max(0,stop-max(start,end));end=max(end,stop)
native_main_min=count*tp*(length//64)*393216
checks['native_payload_all_main_states']=sum(x[2] for x in api)>=native_main_min+sum(mamba.values())+sum(sum(v.values()) for v in state.values())
passed=bool(checks) and all(checks.values());(w/'E2E_CHECK.json').write_text(json.dumps(dict(passed=passed,checks=checks),indent=2)+'\n')
window=(max(x['submit_ns']+round(x['request_ms']*1e6) for x in qs)-min(x['submit_ns'] for x in qs))/1e9
ttft=sorted(x['ttft_ms'] for x in qs)
api_scope=f"Sender native batch_transfer_sync activity union across {p['rounds']} formal waves; not pureIBhardwaretime; measurement logging only"
result=dict(scene='pd',baseline=p['baseline_label'],requests=len(qs),outputs=sum(x['output_tokens'] for x in qs),complete_measured_window_s=window,full_window_output_token_s=sum(x['output_tokens'] for x in qs)/window,client_ttft_p50_s=statistics.median(ttft)/1000,client_ttft_p95_s=ttft[math.ceil(.95*len(ttft))-1]/1000,client_tpot_mean_s=statistics.mean(x['tpot_ms'] for x in qs)/1000,decode_graph_exercised=actual['decode']['observed_true'],prefill_graph_exercised=actual['prefill']['observed_true'],historical_cached_tokens=sum(x['prefill_cached_tokens'] for x in qs),historical_recomputed_tokens=sum(prefix-x['prefill_cached_tokens'] for x in qs),rdma_api_activity_union_s=union/1e9,transmitted_payload_bytes=sum(x[2] for x in api),native_uncompressed=True,actual_graph=actual,accuracy_verified=False,API_scope=api_scope)
(w/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');(w/'QUALIFICATION.json').write_text(json.dumps(dict(passed=passed,checks=checks),indent=2)+'\n')
print(json.dumps(result));assert passed,checks
