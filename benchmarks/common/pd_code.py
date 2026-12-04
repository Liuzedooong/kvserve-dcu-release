"""Build identical Python mounts for Prefill and Decode from one release."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


PACKAGE = '/usr/local/lib/python3.10/dist-packages/'
ROLES = ('prefill', 'decode')
ADDED_MODULES = frozenset({
    'lightop/quant/qwen_prefill_quant_runtime.py',
    'sglang/kernels/ops/attention/fla/gdn_kkt_filled.py',
    'sglang/kernels/ops/attention/fla/gdn_kkt_grouped.py',
    'sglang/srt/layers/hc_adjacent.py',
    'sglang/srt/layers/hc_folded.py',
    'sglang/srt/layers/hc_packed.py',
    'sglang/srt/layers/hc_recompute.py',
    'sglang/srt/layers/qwen_prefill_gdn_layout.py',
})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(root, work, plan, env, numa):
    requested = {}
    for role in ROLES:
        role_env = dict(env, KVSERVE_PD_ROLE=role, KVSERVE_PD_NUMA=numa[role],
                        KVSERVE_PLAN_ONLY='1', KVSERVE_PD_COLLECT_CODE_BINDS='1')
        lines = subprocess.check_output(plan['commands']['server'], env=role_env, text=True)
        requested[role] = {}
        for line in lines.splitlines():
            source, target, mode = line.split(':')
            if mode != 'ro' or not target.startswith(PACKAGE) or target in requested[role]:
                raise ValueError(f'Invalid or duplicate {role} Python mount: {line}')
            from_work = Path(source).relative_to(work)
            requested[role][target] = work / from_work

    release_hashes = json.loads((root / 'MANIFEST.json').read_text())['files']
    mounted = work / 'pd-code'
    mounted.mkdir()
    shutil.copyfile(Path(__file__).with_name('pd_code_dispatch.py'),
                    work / 'lc-overlay/kvserve_pd_code_dispatch.py')
    bindings, receipt = [], {}
    for target in sorted(requested['prefill'].keys() | requested['decode'].keys()):
        relative = target.removeprefix(PACKAGE)
        by_role = {role: requested[role].get(target) for role in ROLES}
        supplied = by_role['prefill'] or by_role['decode']
        if by_role['prefill'] == by_role['decode'] or relative in ADDED_MODULES:
            source = supplied
        else:
            source = mounted / 'modules' / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            variants = {}
            for role, original in by_role.items():
                if original is None:
                    folder = ('sglang/python' if relative.startswith('sglang/')
                              else 'sglang/overlays/pd/image-base')
                    original = root / folder / relative
                    if sha(original) != release_hashes[original.relative_to(root).as_posix()]:
                        raise ValueError(f'Image source snapshot failed verification: {original}')
                variant = mounted / 'variants' / role / relative
                variant.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, variant)
                variants[role] = dict(path=variant.relative_to(work).as_posix(), sha256=sha(variant))
            paths = {role: variant['path'] for role, variant in variants.items()}
            source.write_text(
                '# Generated from the delivered Prefill and Decode sources.\n'
                'from kvserve_pd_code_dispatch import load as _kvserve_load\n'
                f'_kvserve_load(globals(), {paths!r})\n'
                'del _kvserve_load\n', encoding='utf-8')
        bindings.append(f'{source.relative_to(work).as_posix()}:{target}:ro\n')
        record = dict(source=source.relative_to(work).as_posix())
        if source.is_dir():
            record['files'] = {p.relative_to(source).as_posix(): sha(p)
                               for p in sorted(source.rglob('*')) if p.is_file()}
        else:
            record['sha256'] = sha(source)
        if source.is_relative_to(mounted):
            record['variants'] = variants
        receipt[target] = record

    (mounted / 'mounts.txt').write_text(''.join(bindings), encoding='utf-8')
    receipt_path = work / 'PD_CODE_RECEIPT.json'
    receipt_path.write_text(json.dumps({'mounts': receipt, 'image': plan['image'],
                                        'dispatcher_sha256': sha(work / 'lc-overlay/kvserve_pd_code_dispatch.py')},
                                       indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return dict(receipt_sha256=sha(receipt_path), mount_count=len(receipt))


def verify_containers(work, tag, plan):
    receipt_path = work / 'PD_CODE_RECEIPT.json'
    digest = sha(receipt_path)
    assert digest == plan['pd_code']['receipt_sha256'], 'P/D code receipt changed'
    receipt = json.loads(receipt_path.read_text())
    assert sha(work / 'lc-overlay/kvserve_pd_code_dispatch.py') == receipt['dispatcher_sha256']
    expected = {destination: str(work / record['source'])
                for destination, record in receipt['mounts'].items()}
    for record in receipt['mounts'].values():
        source = work / record['source']
        if 'files' in record:
            for relative, checksum in record['files'].items():
                assert sha(source / relative) == checksum, relative
        else:
            assert sha(source) == record['sha256'], source
        for variant in record.get('variants', {}).values():
            assert sha(work / variant['path']) == variant['sha256'], variant['path']

    for role in ROLES:
        evidence = work / f'evidence-kvserve-unified-{tag}-{role}'
        info = json.loads((evidence / 'container.json').read_text())[0]
        assert info['Image'] == receipt['image'], role
        assert f'KVSERVE_PD_ROLE={role}' in info['Config']['Env'], role
        active = {}
        for mount in info['Mounts']:
            destination = mount['Destination']
            if destination.startswith(PACKAGE):
                assert not mount['RW'], (role, destination)
                active[destination] = mount['Source']
        assert active == expected, (role, set(active.items()) ^ set(expected.items()))
        assert f'PD_CODE_RECEIPT_SHA256={digest}' in (work / f'{role}-srun.log').read_text(), role
    (work / 'PD_CODE_CHECK.json').write_text(json.dumps({
        'passed': True, 'roles': list(ROLES), 'image': receipt['image'],
        'shared_python_mounts': len(expected), 'receipt_sha256': digest,
    }, indent=2) + '\n', encoding='utf-8')
