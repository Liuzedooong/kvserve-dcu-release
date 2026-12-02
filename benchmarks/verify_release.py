#!/usr/bin/env python3
"""CPU-only release verification; never starts models, masters or GPU jobs."""
import ast,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if os.name=='nt' and not str(ROOT).startswith('\\\\?\\'):ROOT=Path('\\\\?\\'+str(ROOT))
sys.path.insert(0,str(ROOT/'benchmarks/common'))
import runtime as rt

def main():
    manifest=rt.read(ROOT/'MANIFEST.json')
    rt.checked([sys.executable, ROOT/'benchmarks/verify_package.py'])
    maps=rt.read(ROOT/'kvserve/FILE_MAP.json')
    for group,m in maps.items():
        for dst,src in m.items():
            assert (ROOT/src).is_file(),(group,dst,src)
            assert '..' not in Path(dst).parts and not Path(dst).is_absolute()
    # Role-specific bodies have different optimization hooks. Check semantics
    # as well as mount closure so a valid-but-slower Decode alias cannot recur.
    pf=ROOT/maps['pd']['hc-kernels/qwen4_exp.py']
    dc=ROOT/maps['pd']['profiling/qwen4_exp_decode_split.py']
    assert pf!=dc,'P/D Prefill must retain its own HC model body'
    for hook in ('load_prefill_hc_mode()', 'combine_for_next_mix', 'hc_input_norm',
                 'hc_following', 'prefill_hc_chain_enabled()'):
        assert hook in pf.read_text(), hook
    assert '"M"' in (ROOT/maps['pd']['profiling/gdn_layout.py']).read_text()
    for group in maps.values():
        for source in group.values():
            assert source in manifest['files'], source
    pd_profile=maps['pd']['lc-overlay/qwen_mixhq_profile.py']
    assert maps['store']['overlay/qwen_mixhq_profile.py']==pd_profile
    for name, target in manifest.get('symlinks',{}).items():
        alias = ROOT/name
        assert alias.is_symlink() and os.readlink(alias)==target and alias.resolve().is_relative_to(ROOT)
    os.environ['KVSERVE_REQUEST_PREFETCH']='999'
    assert 'KVSERVE_REQUEST_PREFETCH' not in rt.clean_environment()
    os.environ.pop('KVSERVE_REQUEST_PREFETCH')
    parsed=0
    # Immutable image package is preserved as input; verify every integration,
    # adapter and framework overlay we actually ship for execution.
    for p in ROOT.rglob('*.py'):
        if 'sglang/python' in p.relative_to(ROOT).as_posix():continue
        ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p));parsed+=1
    shells=list((ROOT/'benchmarks').rglob('*.sh'))+[ROOT/'env.sh']
    if os.name!='nt' and shutil.which('bash'):
        for p in shells:rt.checked(['bash','-n',p])
    else:assert os.name=='nt','bash is required on the cluster'
    sys.path.insert(0,str(ROOT))
    import kvserve
    assert tuple(kvserve.SCENARIOS)==('pd','ssd_l3','hbm_cpu_offload')
    plan_root=Path(os.environ.get('KVSERVE_QA_ROOT',str(ROOT.parent/('validation-plans-'+str(time.time_ns())))))
    plan_root.mkdir(parents=True,exist_ok=False)
    rendered=[]
    cases=[(scene,graph,'kvserve',None) for scene in kvserve.SCENARIOS for graph in ('decode','both','none')]
    cases += [('pd','decode',arm,length) for length in (32768,49152,65536) for arm in ('kvserve',)]
    for scene,graph,arm,length in cases:
        tag='qa-'+scene+'-'+arm+'-'+graph+(f'-{length}' if length else '');d=plan_root/tag
        cmd=[sys.executable,str(ROOT/'benchmarks/run.py'),scene,'--tag',tag,'--graph',graph,'--job-id','QA_PLAN_ONLY','--workdir',str(d)]
        if scene=='pd':
            cmd += ['--length',str(length or 4096),'--concurrency','20']
            if length: cmd += ['--pd-coalesced','--arm',arm,'--smoke']
        rt.checked(cmd,stdout=subprocess.DEVNULL)
        p=rt.read(d/'PLAN.json');assert p['graph_requested']=={'prefill':graph=='both','decode':graph!='none'}
        assert not p['actual_graph_verified'] and not p['accuracy_verified']
        materialized_profile=d/('lc-overlay' if scene=='pd' else 'overlay')/'qwen_mixhq_profile.py'
        assert rt.digest(materialized_profile)==manifest['files'][pd_profile]
        if scene!='pd':rt.checked([sys.executable,str(d/'build_receipt.py'),'verify'],stdout=subprocess.DEVNULL)
        if os.name!='nt':
            roles=('prefill','decode') if scene=='pd' else ('store',)
            for role in roles:
                env=rt.environment(p);env['KVSERVE_PLAN_ONLY']='1'
                if scene=='pd':
                    env.update(KVSERVE_PD_ROLE=role,KVSERVE_PD_NUMA='6,5' if role=='prefill' else '0,3')
                    run=['bash',str(d/'worker.sh'),str(d),env['QWEN_BENCH_PROFILE']]
                else:run=p['commands']['server']
                out=subprocess.check_output(run,env=env,cwd=d,text=True)
                argv=json.loads(out.strip().splitlines()[-1])
                assert argv[:2]==['docker','run']
                assert ('--cuda-graph-backend-decode' in argv)==(graph!='none')
                assert ('--cuda-graph-backend-prefill' in argv)==(graph=='both')
                if graph=='none':assert '--disable-cuda-graph' in argv or '--disable-decode-cuda-graph' in argv
                elif graph=='decode':assert '--disable-prefill-cuda-graph' in argv
                for i,v in enumerate(argv):
                    if v=='-v':
                        source=argv[i+1].split(':')[0]
                        if source.startswith(str(d)):assert Path(source).exists(),source
                env_args={argv[i+1].split('=',1)[0]:argv[i+1].split('=',1)[1] for i,v in enumerate(argv[:-1]) if v=='-e' and '=' in argv[i+1]}
                if length:
                    assert p['new_input']==128 and p['requests_per_round']==20
                    assert env_args.get('QWEN_D256_PAGE_BASE')==('1' if arm=='kvserve' else None)
                    assert env_args.get('QWEN_TUNE_DEFER_KV')=='1'
                    if role=='prefill':
                        assert argv[argv.index('--chunked-prefill-size')+1]=='32768'
                        assert argv[argv.index('--max-prefill-tokens')+1]=='32768'
                        assert argv[argv.index('--max-mamba-cache-size')+1]=='120'
                    else:
                        assert argv[argv.index('--decode-log-interval')+1]=='1'
                if scene!='pd':
                    assert argv[argv.index('--kv-cache-dtype')+1]=='fp8_e5m2'
                    assert env_args['KVSERVE_COMPOSED_CODEC']=='lc67'
                    assert env_args['KVSERVE_NUMA_TRANSPORT']==p['env']['KVSERVE_NUMA_TRANSPORT']
                    assert env_args['KVSERVE_HC_DYNAMIC']=='2'
                    if scene=='hbm_cpu_offload':
                        assert env_args['KVSERVE_CACHE_TIER']=='cpu' and '/localssd' not in ' '.join(argv)
                        assert env_args['KVSERVE_CPU_CACHE_GIB']=='8'
                rt.write(d/(role+'-docker-plan.json'),argv)
                rendered.append(dict(scene=scene,arm=arm,role=role,mounts_resolved=True,graph=graph,graph_flags_match=True))
                if scene!='pd':
                    code=Path((d/(tag+'.code-path.txt')).read_text().strip()).resolve()
                    assert code.parent==Path('/dev/shm') and code.name.startswith('zedong-q38-lcfull-code-')
                    shutil.rmtree(code)
    result=dict(kind='static_and_launch_plan_validation_only',source_manifest_sha256=rt.digest(ROOT/'MANIFEST.json'),source_integrity=True,python_files_parsed=parsed,bash_syntax_checked=os.name!='nt' and bool(shutil.which('bash')),scenarios=list(kvserve.SCENARIOS),plans=len(cases),docker_command_branches=rendered,plan_root=str(plan_root),models_started=False,gpu_tests_run=False,graph_runtime_verified=False,accuracy_verified=False)
    rt.write(plan_root/'VALIDATION.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
