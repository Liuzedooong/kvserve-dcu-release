"""Run one isolated, versioned arm; never route RAW through LC launchers."""
from pathlib import Path
import argparse
import collections
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ROOT/'benchmarks/common/retained'
sys.path.insert(0, str(SUPPORT))
sys.path.insert(0, str(ROOT/'benchmarks/common'))
import runtime as rt


def runtime_config(c):
    """Normalize legacy input to the benchmark arm used by every new run."""
    c = dict(c)
    arm = rt.normalize_arm(c['arm'])
    if rt.normalize_arm(c.get('test_group', arm)) != arm:
        raise ValueError('Test group / arm mismatch')
    if rt.normalize_arm(c.pop('runtime_arm', arm)) != arm:
        raise ValueError('Legacy runtime arm / arm mismatch')
    c.update(arm=arm, test_group=arm)
    return c


def engine():
    spec = importlib.util.spec_from_file_location('release_engine', ROOT/'benchmarks/engine.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def arguments(c):
    argv = ['engine.py', c['scene'], '--length', str(c['length']), '--concurrency', str(c['concurrency']),
            '--rounds', str(c['rounds']), '--output', str(c['output']), '--graph', c['graph'],
            '--job-id', c['job_id'], '--node', c['node'], '--cards', c['cards'],
            '--port', str(c.get('port', 18960 if c['scene'] == 'pd' else 18953)), '--tag', c['tag'],
            '--workdir', c['workdir']]
    if c['scene'] == 'pd':
        argv += ['--arm', c['arm'], '--pd-coalesced', '--pd-codec', 'fp8-v127',
                 '--requests', str(c['concurrency']), '--pd-tp', str(c.get('pd_tp', 2)),
                 '--pd-ib', c.get('pd_ib', 'shca_0'), '--pd-warmups', str(c.get('pd_warmups', 3)), '--decode-node', c['decode_node'],
                 '--decode-cards', c['decode_cards'], '--prefill-numa', c['prefill_numa'],
                 '--decode-numa', c['decode_numa'], '--prefill-ip', c['prefill_ip'],
                 '--decode-ip', c['decode_ip']]
        if c['arm'] == 'kvserve':
            argv += ['--pd-lc-submit', 'bulk', '--pd-lc-frame-pages', str(c.get('pd_frame_pages', 256))]
    else:
        argv += ['--store-tp', str(c.get('store_tp',4))]
        if c['scene']=='hbm_cpu_offload':
            argv += ['--cpu-gib', str(c.get('rank_cpu_gib') or 16)]
        if c.get('store_ip'):
            argv += ['--store-ip', c['store_ip']]
    return argv


def prepare_pd(c, r):
    sys.argv = arguments(c)
    a = r.parse()
    topology = {key:c[key] for key in ('node','decode_node','cards','decode_cards',
                'prefill_numa','decode_numa','prefill_ip','decode_ip')}
    topology.update(port=a.port, pd_tp=a.pd_tp, pd_ib=a.pd_ib,
                    pd_warmups=a.pd_warmups, pd_frame_pages=a.pd_lc_frame_pages)
    existing = Path(c['workdir'])/'PLAN.json'
    if existing.is_file():
        # A shared work directory was already materialized by the P controller.
        plan = rt.read(existing)
        for key in ('scene', 'arm', 'length', 'output', 'concurrency', 'rounds', 'tag'):
            assert plan[key] == c[key], (key, plan[key], c[key])
        assert plan['source_delivery'] == str(ROOT)
        assert plan['graph_requested'] == c['graph_requested'], 'Existing work has different graph settings'
        assert plan['job_id'] == c['job_id'], 'Existing work belongs to another allocation'
        assert plan['source_manifest_sha256'] == rt.digest(ROOT/'MANIFEST.json'), 'Existing work uses a different delivery version'
        assert plan.get('test_group') == c['test_group']
        assert plan.get('launch_topology') == topology, 'Existing work has different nodes/cards/network/NUMA'
        return a, existing.parent, plan
    w, plan = rt.prepare(a)
    if c['arm'] == 'raw':
        shutil.copyfile(SUPPORT/'clean_raw_launch.sh', w/'worker.sh')
        shutil.copytree(ROOT/'sglang/raw_compat', w/'raw-compat')
        allowed = {'KVOPT_VARIANT', 'KVSERVE_PREFILL_GRAPH', 'KVSERVE_ROLE', 'KVSERVE_PORT',
                   'KVSERVE_PHYSICAL_CARDS', 'KVSERVE_MODEL_PATH', 'KVSERVE_RUN_TAG',
                   'QWEN_TUNE_LENGTHS', 'QWEN_BENCH_PROFILE'}
        plan['env'] = {k:v for k,v in plan['env'].items() if k in allowed or k.startswith('KVSERVE_PD_')}
        plan.update(arm='raw', baseline_label='RAW: correctness-only QSA/PLE compatibility; vendor execution and transport',
                    codec_selected=None, codec_source_scope='uncompressed', pd_coalesced=False,
                    matched_client_shared_history=True, new_input=128,
                    removed_all_custom_performance_overlays=True,
                    correctness_only_manifest=rt.read(w/'raw-compat/MANIFEST.json'),
                    raw_baseline_profile='vendor_compat_noopt')
        image = rt.read_json_command(['docker', 'image', 'inspect', rt.IMAGE])[0]
        plan['vendor_image_control_env'] = [x for x in image['Config'].get('Env', []) if
            x.startswith(('QWEN_', 'KVSERVE_', 'SGLANG_USE_', 'SGLANG_FORCE_', 'SGLANG_W4A8_', 'W8A8_SUPPORT_METHODS='))]
        plan['required_vendor_backend_override'] = {'SGLANG_W4A8_TPMOE_BACKEND':'aiter'}
    else:
        p = w/'worker.sh'
        text = p.read_text()
        needle = 'if [[ ${KVSERVE_SMOKE:-0} == 1 ]]; then'
        assert text.count(needle) == 1
        p.write_text(text.replace(needle, 'if true; then'))
        plan['decode_usage_log_interval'] = 1
    plan.update(source_delivery=str(ROOT), test_group=c['test_group'], launch_topology=topology)
    rt.write(w/'PLAN.json', plan)
    return a, w, plan


def run_pd(c, prepare_only=False):
    r = engine()
    a, w, plan = prepare_pd(c, r)
    if prepare_only:
        return
    # Both nodes have the same independent package. Materialize the same run
    # path on D even when /dev/shm is node-local; no reference to old experiments.
    subprocess.run(r.srun(a, a.decode_node, ['python3', Path(__file__).resolve(),
        '--config-json', json.dumps(c, separators=(',', ':')), '--prepare-only']), check=True)
    original = rt.checked

    def checked(cmd, **kwargs):
        if len(cmd) > 1 and str(cmd[1]).endswith('/analyze.py'):
            name = 'evidence-kvserve-unified-'+c['tag']+'-decode'
            # Only fetch when work is node-local; shared work already has it.
            if not (w/name/'container.json').exists():
                payload = subprocess.check_output(r.srun(a, a.decode_node,
                    ['tar', '-czf', '-', '-C', w, name]), timeout=90)
                with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
                    archive.extractall(w, filter='data')
            if c['arm'] == 'raw':
                return subprocess.run(['python3', SUPPORT/'raw_clean_analyze.py', w], check=True)
        return original(cmd, **kwargs)

    rt.checked = checked
    try:
        r.execute_pd(a, w, plan)
        assert rt.read(w/'QUALIFICATION.json')['passed']
        if c['arm'] == 'kvserve':
            rt.pd_code.verify_containers(w, c['tag'], plan)
            verify_pd_kvserve(w, c)
        rt.write(w/'RUN_EXIT.json', dict(success=True, accuracy_verified=False))
    finally:
        rt.checked = original


def verify_pd_kvserve(w, c):
    import re
    rows = [json.loads(v) for v in (w/'client.log').read_text().splitlines() if v.startswith('{')]
    rooms = {str(v['room']) for v in rows if v['event'] == 'request' and not v['warmup']}
    text = (w/('evidence-kvserve-unified-'+c['tag']+'-prefill')/'model.log').read_text()
    pages = collections.Counter()
    bulk = collections.Counter()
    reuse = collections.Counter()
    for line in text.splitlines():
        rank = re.search(r'\bTP(\d+)\b', line)
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        if not rank or fields.get('room') not in rooms:
            continue
        key = (fields['room'], rank[1])
        if 'QWEN_PACKET127_SEND ' in line:
            pages[key] += int(fields['pages'])
        if 'QWEN_BULK_ENCODE ' in line:
            bulk[key] += int(fields['pages'])
        if 'QWEN_REUSE_HIT ' in line and fields.get('verified') == '0':
            reuse[key] += int(fields['pages'])
    count = c['rounds']*c['concurrency']*c.get('pd_tp', 2)
    expected = c['length']//64
    checks = dict(all_pages_each_request_rank=len(pages) == count and set(pages.values()) == {expected} and {int(r) for _, r in pages} == set(range(c.get('pd_tp', 2))),
                  bulk_or_reuse_all_pages=len(bulk+reuse) == count and set((bulk+reuse).values()) == {expected},
                  reuse_exercised=sum(reuse.values()) > 0)
    decode = (w/('evidence-kvserve-unified-'+c['tag']+'-decode')/'model.log').read_text()
    conv = set()
    for line in decode.splitlines():
        match = re.search(r'\bTP(\d+)\b.*GDN_CONV130_RESTORE room=(\d+) ', line)
        if match and match[2] in rooms and 'full_graph=1' in line:
            conv.add((match[2], match[1]))
    checks['full_gdn_conv_restore_each_request_rank'] = conv == set(pages)
    rt.write(w/'E2E_CHECK.json', dict(passed=all(checks.values()), checks=checks,
             reused_pages=sum(reuse.values()), completed_conv_restores=len(conv)))
    assert all(checks.values()), checks


def prepare_store_runtime(w, plan, window):
    from apply_lc_ple import apply as apply_ple
    from apply_lc_ingress100 import apply as apply_ingress

    apply_ple(w)
    apply_ingress(w)
    plan['env']['KVSERVE_LC_INGRESS_WAIT_MS'] = str(window)
    rt.write(w/'PLAN.json', plan)
    m = rt.read(w/'LC_BURST_COMPAT.json')
    m.update(window_ms=window, rollback_control=window == 0)
    rt.write(w/'LC_BURST_COMPAT.json', m)
    p = w/'start.sh'
    text = p.read_text()
    assert text.count('mounts=(-v') == 1
    text = text.replace('mounts=(-v', f'mounts=(-e KVSERVE_LC_INGRESS_WAIT_MS={window} -v', 1)
    text = text.replace('set -euo pipefail', 'set -euo pipefail\ndocker(){ if [[ "$1" == run ]]; then (cd "${HOME:?}" && command docker "$@"); else command docker "$@"; fi; }', 1)
    p.write_text(text)
    before = rt.read(w/'BUILD_RECEIPT.json')
    before['before_compat_sources'] = before['sources']
    spec = importlib.util.spec_from_file_location('build_receipt', w/'build_receipt.py')
    receipt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(receipt)
    before['sources'] = receipt.sources()
    before['deployment_change'] = 'Same retained LC PLE + ingress sources; explicit per-case ingress window and allowed Docker named-volume cwd.'
    rt.write(w/'BUILD_RECEIPT.json', before)


def run_store_kvserve(c, materialize_only=False):
    r = engine()
    sys.argv = arguments(c)
    a = r.parse()
    w, plan = rt.prepare(a)
    plan.update(test_group=c['test_group'])
    prepare_store_runtime(w, plan, c['lc_ingress_ms'])
    if materialize_only:
        rt.write(w/'PREPARED_ONLY.json', dict(gpu_benchmark_started=False))
        return
    r.execute_store(a, w, plan)
    checks = []
    evidence = w/('evidence-zedong-q38-lcfull-'+c['tag'])
    for rank in range(a.store_tp):
        events = [json.loads(v) for v in (evidence/f'rank{rank}.jsonl').read_text().splitlines()]
        ple = [v for v in events if v['event'] == 'ple_codec_startup_check']
        assert len(ple) == 1 and ple[0]['passed'] and ple[0]['bytes_per_state'] > 0
        checks.extend(ple)
    rt.write(w/'PLE_QUALIFICATION.json', dict(passed=True, checks=checks,
             lossless_codec_roundtrip=True, generative_accuracy_verified=False))
    assert rt.read(w/'QUALIFICATION.json')['passed']
    rt.write(w/'RUN_EXIT.json', dict(success=True, accuracy_verified=False))


def run_store_raw(c):
    # Frozen model command and bridge hashes. Only the Slurm allocation label
    # follows the current job, never an env/model tuning flag.
    os.environ['KVSERVE_COMPARE_OUTPUT'] = c['output_root']
    os.environ['KVSERVE_COMPARE_CASE_TAG'] = c['tag']
    import raw_store_case
    options = {'rounds': c['rounds']}
    if c.get('store_tp',4)==8:
        options.update(tp=8, length=c['length'], graph=c['graph'])
        if c.get('store_ip'):
            options['store_ip'] = c['store_ip']
    raw_store_case.run(c['scene'], c['concurrency'], **options)
    w = Path(c['workdir'])
    plan = rt.read(w/'PLAN.json')
    plan.update(arm='raw', test_group='raw')
    rt.write(w/'PLAN.json', plan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config-json', required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--materialize-only', action='store_true', help='CPU-only packaging audit; never launch a model.')
    a = p.parse_args()
    c = runtime_config(json.loads(a.config_json))
    try:
        if c['scene'] == 'pd':
            run_pd(c, a.prepare_only or a.materialize_only)
        elif a.prepare_only:
            raise ValueError('prepare-only is for the remote P/D worker')
        elif c['arm'] == 'raw':
            if a.materialize_only:
                w = Path(c['workdir'])
                w.mkdir(parents=True, exist_ok=False)
                shutil.copytree(ROOT/'kvserve/adapters/raw_store', w/'raw_compat')
                (w/('control-'+c['tag'])).mkdir()
                subprocess.run(['python3', SUPPORT/'launch_raw_store.py', w,
                    'ssd' if c['scene'] == 'ssd_l3' else 'cpu', '--concurrency', str(c['concurrency']),
                    '--tag', c['tag'], '--tp', str(c.get('store_tp',4)),
                    '--length', str(c['length']), '--graph', c['graph'],
                    '--host', c.get('store_ip') or rt.STORE_HOSTS['f14r2n18'], '--plan'], check=True)
                rt.write(w/'PREPARED_ONLY.json', dict(gpu_benchmark_started=False))
            else:
                run_store_raw(c)
        else:
            run_store_kvserve(c, a.materialize_only)
        if not (a.prepare_only or a.materialize_only):
            for name in ('PLAN.json', 'RESULT.json', 'QUALIFICATION.json'):
                file = Path(c['workdir'])/name
                if file.exists():
                    record = rt.read(file)
                    record.update(arm=c['arm'], test_group=c['test_group'])
                    rt.write(file, record)
    except BaseException:
        w = Path(c['workdir'])
        if w.is_dir():
            rt.write(w/'RUN_EXIT.json', dict(success=False, error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
