"""Require evidence that the requested path actually ran, beyond HTTP success."""
from pathlib import Path
import json,re,sys
w=Path(sys.argv[1]);plan=json.loads((w/'PLAN.json').read_text())
data=[json.loads(s) for s in (w/'client.log').read_text().splitlines() if s.startswith('{')]
req=[q for q in data if q.get('event')=='request' and not q.get('warmup')]
profile=plan['env']['QWEN_BENCH_PROFILE']
logs={p:(w/f'{profile}-{p}.log').read_text(errors='replace') for p in ('prefill','decode')}
checks={}
checks['complete_request_count']=len(req)==plan['requests_per_round']*plan['rounds']
checks['pure_input_no_prefix_hit']=bool(req) and all(q['input_tokens']==plan['length'] and q['prefill_meta']['prompt_tokens']==plan['length'] and q['prefill_meta'].get('cached_tokens')==0 for q in req)
checks['all_expected_outputs']=all(q['output_tokens']==plan['output'] for q in req)
if plan['arm']!='raw' and plan['env'].get('KVSERVE_PD_PACKET127')=='1':
 for role,text in logs.items():
  checks[role+'_packet127_both_ranks']=all(f'QWEN_PACKET127_READY layers=12 rank={r} ' in text for r in (0,1))
  checks[role+'_gdn130_loaded']=text.count('GDN130_PD_READY')>=2
 rows=re.findall(r'\bTP(\d+)\b[^\n]*?QWEN_PACKET127_SEND room=(\d+) pages=(\d+) tokens=(\d+)',logs['prefill'])
 counts={}
 for rank,room,pages,tokens in rows:
  k=(int(room),int(rank));counts[k]=counts.get(k,0)+int(tokens)
 checks['12_layer_packet127_covers_every_input']=all(counts.get((q['room'],r))==plan['length'] for q in req for r in (0,1))
 checks['qsa_bundled_no_duplicate_wire']=not any(re.search(r'room='+str(q['room'])+r'\b[^\n]*kind=qwen_qsa_pages\b',logs['prefill']) for q in req)
 checks['gdn130_restores_every_input']=all(re.search(r'GDN_INT4_RESTORE room='+str(q['room'])+r'\b[^\n]*native130=1',logs['decode']) for q in req)
 checks['no_old_hadamard_main']=not any(re.search(r'QWEN_SPLIT_SEND room='+str(q['room'])+r'\b',logs['prefill']) for q in req)
result={'passed':all(bool(v) for v in checks.values()),'checks':{k:bool(v) for k,v in checks.items()},'generated_answer_accuracy_tested':False}
(w/'INTEGRATION_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if not result['passed']:raise SystemExit(1)
