#!/usr/bin/env python3
"""Sequential matched RAW / KVServe comparisons. Plan by default."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks/common'))
import runtime as rt

PD_TP8_CARDS = '0,1,2,3,4,5,6,7'
PD_TP8_NUMA = '0,3,2,1,4,7,6,5'
PD_TP8_HCA = json.dumps({gpu: f'shca_{gpu//2}' for gpu in range(8)}, separators=(',', ':'))


def parse(argv=None):
    args = sys.argv[1:] if argv is None else argv
    scene = args[0] if args else None
    store_cli = scene in ('ssd_l3', 'hbm_cpu_offload')
    descriptions = {
        'ssd_l3': 'SSD L3: matched Raw/KVServe at 64K history, C8 and C16.',
        'hbm_cpu_offload': 'HBM+CPU offload: matched Raw/KVServe. TP8 defaults to 128K history and C16.',
    }
    example = (f'Example: bash benchmarks/{scene}/run.sh --tp 8 --job-id JOB --execute'
               if store_cli else None)
    p = argparse.ArgumentParser(description=descriptions.get(scene, __doc__), epilog=example)
    p.add_argument('scene', choices=('pd', 'ssd_l3', 'hbm_cpu_offload'), help=argparse.SUPPRESS if store_cli else None)
    lengths_help = {
        'ssd_l3': 'History tokens: 65536.',
        'hbm_cpu_offload': 'History tokens: 131072 (TP8 default) or 65536 (TP4 default).',
    }
    p.add_argument('--length', type=int, help=lengths_help.get(scene, 'Default: P/D TP8 32K, otherwise 64K.'))
    p.add_argument('--group', choices=('both', 'raw', 'kvserve'), default='both',
                   help='Select both matched groups or run a single group.')
    p.add_argument('--port', type=int, help=argparse.SUPPRESS if store_cli else 'P/D service base port; Store is fixed at 18953.')
    concurrency_help = {
        'ssd_l3': 'Eight or sixteen requests per wave (default: run both).',
        'hbm_cpu_offload': 'Eight or sixteen requests per wave (default: TP8 16, TP4 both).',
    }
    p.add_argument('--concurrency', type=int, nargs='+',
                   help=concurrency_help.get(scene, 'Default: P/D TP8 40, P/D TP2 20.'))
    p.add_argument('--rounds', type=int, choices=(1, 2, 3, 4), default=4,
                   help='Measured waves per group (default: 4).')
    p.add_argument('--graph', choices=('decode', 'none'), help='Default: decode. Graph off is available for TP8.'
                   if store_cli else 'Default: none for P/D TP8, decode otherwise.')
    p.add_argument('--job-id', default=os.environ.get('SLURM_JOB_ID'),
                   help='Slurm allocation id. Defaults to SLURM_JOB_ID.')
    p.add_argument('--node', default='f14r2n18', help='Execution node (default: f14r2n18).')
    p.add_argument('--cards', help='Store: TP8 cards 0–7, TP4 cards 4–7.'
                   if store_cli else 'Store 4,5,6,7; P/D default 6,7.')
    p.add_argument('--tp', type=int, choices=(4, 8) if store_cli else (2, 4, 8),
                   help='Tensor parallel size (default: 4).' if store_cli else 'TP per node. P/D supports 2/8; Store supports 4/8.')
    if store_cli:
        p.set_defaults(pd_tp=None, decode_node='f14r2n19', decode_cards=None, pd_ib=None,
                       pd_warmups=None, prefill_numa=None, decode_numa=None,
                       prefill_ip='12.6.14.38', decode_ip='12.6.14.39')
    else:
        p.add_argument('--decode-node', default='f14r2n19')
        p.add_argument('--decode-cards')
        p.add_argument('--pd-tp', type=int, choices=(2, 8), help='Alias for --tp in P/D.')
        p.add_argument('--pd-ib', type=rt.parse_ib_devices, help='One HCA or a JSON map of logical GPU id to HCA.')
        p.add_argument('--pd-warmups', type=int, choices=range(9), help='Default: 6 for P/D TP8, 3 for P/D TP2.')
        p.add_argument('--prefill-numa')
        p.add_argument('--decode-numa')
        p.add_argument('--prefill-ip', default='12.6.14.38')
        p.add_argument('--decode-ip', default='12.6.14.39')
    p.add_argument('--tag', default='cmp-'+time.strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--workdir', required=not store_cli,
                   help='New absolute output directory. Defaults to a unique /dev/shm directory.'
                   if store_cli else 'A new absolute directory, e.g. /dev/shm/kvserve-compare-<id>.')
    p.add_argument('--execute', action='store_true', help='Launch models; omitted: save plans only, no GPU access.')
    p.add_argument('--on-node', action='store_true', help=argparse.SUPPRESS)
    order = dict(dest='order', choices=('raw-first', 'kvserve-first'))
    if store_cli:
        p.add_argument('--order', default='raw-first', help='Group order (default: raw-first).', **order)
        p.add_argument('--pd-order', default=argparse.SUPPRESS, help=argparse.SUPPRESS, **order)
    else:
        p.add_argument('--order', '--pd-order', default='raw-first', **order)
    a = p.parse_args(argv)
    is_pd = a.scene == 'pd'
    if a.pd_tp is not None and (not is_pd or a.tp not in (None, a.pd_tp)):
        p.error('--pd-tp is a P/D alias and must agree with --tp')
    a.tp = a.tp or a.pd_tp or (2 if is_pd else 4)
    if a.tp not in ((2, 8) if is_pd else (4, 8)):
        p.error('P/D supports TP2/TP8; Store supports TP4/TP8')
    a.pd_tp = a.tp if is_pd else 2
    a.store_tp = None if is_pd else a.tp
    tp8 = is_pd and a.tp == 8
    store8 = not is_pd and a.tp == 8
    default_length = 32768 if tp8 else 131072 if store8 and a.scene == 'hbm_cpu_offload' else 65536
    a.length = default_length if a.length is None else a.length
    a.graph = a.graph or ('none' if tp8 else 'decode')
    a.pd_warmups = a.pd_warmups if a.pd_warmups is not None else (6 if tp8 else 3)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,40}', a.tag):
        p.error('tag must contain at most 41 letters/digits/dot/underscore/hyphen')
    if a.job_id and not str(a.job_id).isdigit():
        p.error('job-id must be numeric')
    if a.execute and (not a.job_id or os.name == 'nt'):
        p.error('--execute requires Linux and --job-id / SLURM_JOB_ID')
    if a.workdir is None:
        a.workdir = f'/dev/shm/kvserve-{a.scene}-{a.tag}-{time.time_ns()}'
    if not Path(a.workdir).is_absolute():
        p.error('workdir must be absolute')
    a.cards = a.cards or ((PD_TP8_CARDS if tp8 else '6,7') if is_pd else PD_TP8_CARDS if store8 else '4,5,6,7')
    a.decode_cards = a.decode_cards or (PD_TP8_CARDS if tp8 else '0,1')
    if tp8:
        known_topology = (
            (a.node, a.decode_node) == ('f14r2n18', 'f14r2n19')
            and a.cards == a.decode_cards == PD_TP8_CARDS
            and all(numa in (None, PD_TP8_NUMA) for numa in (a.prefill_numa, a.decode_numa))
        )
        if known_topology:
            a.prefill_numa = a.prefill_numa or PD_TP8_NUMA
            a.decode_numa = a.decode_numa or PD_TP8_NUMA
            a.pd_ib = a.pd_ib or PD_TP8_HCA
        elif not (a.prefill_numa and a.decode_numa and a.pd_ib):
            p.error('Custom TP8 topology requires explicit Prefill/Decode NUMA and --pd-ib')
    a.pd_ib = a.pd_ib or 'shca_0'
    a.port = a.port if a.port is not None else (18960 if a.scene == 'pd' else 18953)
    if not 1 <= a.port <= 65533:
        p.error('port must be between 1 and 65533')
    if a.scene != 'pd' and a.port != 18953:
        p.error('the validated Store preset uses port 18953')
    a.concurrency = a.concurrency or ([40] if tp8 else [20] if is_pd else [16] if store8 and a.scene == 'hbm_cpu_offload' else [8, 16])
    if len(set(a.concurrency)) != len(a.concurrency):
        p.error('duplicate concurrency')
    if a.scene == 'pd':
        try:
            rt.validate_ib_gpu_map(a.pd_ib, a.pd_tp)
        except ValueError as exc:
            p.error(str(exc))
        a.prefill_numa = a.prefill_numa or ('6,5' if a.cards == '6,7' else None)
        a.decode_numa = a.decode_numa or ('0,3' if a.decode_cards == '0,1' else None)
        for numa in (a.prefill_numa, a.decode_numa):
            if not numa or not re.fullmatch(rf'[0-7](,[0-7]){{{a.pd_tp-1}}}', numa):
                p.error('each P/D card pair requires a matching per-card NUMA mapping')
        concurrency_ok = all(2 <= c <= 64 for c in a.concurrency) if tp8 else a.concurrency == [20]
        if a.length not in (32768, 49152, 65536) or not concurrency_ok:
            p.error('shared-prefix P/D requires length 32768/49152/65536 and concurrency 20 (TP2) or 2–64 (TP8)')
        for value in (a.cards, a.decode_cards):
            try:
                cards = list(map(int, value.split(',')))
            except ValueError:
                p.error('cards must be comma-separated integers')
            if len(cards) != a.pd_tp or len(set(cards)) != a.pd_tp or any(c not in range(8) for c in cards):
                p.error('P/D requires TP distinct cards per node')
        if a.node == a.decode_node:
            p.error('this P/D preset requires two nodes')
    else:
        lengths = (65536, 131072) if store8 and a.scene == 'hbm_cpu_offload' else (65536,)
        if a.length not in lengths or any(c not in (8, 16) for c in a.concurrency):
            p.error(f'Store requires history length in {lengths}, concurrency 8/16 and output16')
        expected_cards = PD_TP8_CARDS if store8 else '4,5,6,7'
        nodes = ('f14r2n18','f14r2n19') if store8 else ('f14r2n18',)
        if a.node not in nodes or a.cards != expected_cards:
            p.error(f'Store TP{a.store_tp} uses {"/".join(nodes)} cards {expected_cards}')
        if not store8 and a.graph != 'decode':
            p.error('The TP4 Store comparison requires Decode graph')
    return a


def legacy_raw_pd(a):
    if (not a.pd_coalesced or a.output != 4 or a.graph not in ('decode', 'none')
            or a.smoke or a.model != rt.MODEL):
        raise SystemExit(
            'Clean RAW P/D is qualified for the shared-prefix preset. Use '
            '--compare --group raw, or --arm raw --pd-coalesced --output 4 '
            'with the bundled model and --graph decode or none.'
        )
    argv = [
        'pd', '--group', 'raw', '--length', str(a.length), '--rounds', str(a.rounds),
        '--graph', a.graph, '--node', a.node, '--decode-node', a.decode_node,
        '--cards', a.cards, '--decode-cards', a.decode_cards,
        '--prefill-numa', a.prefill_numa, '--decode-numa', a.decode_numa,
        '--prefill-ip', a.prefill_ip, '--decode-ip', a.decode_ip,
        '--port', str(a.port), '--tag', a.tag, '--workdir', a.workdir,
    ]
    if a.job_id:
        argv += ['--job-id', a.job_id]
    if a.execute:
        argv += ['--execute']
    return main(argv)


def main(argv=None):
    a = parse() if argv is None else parse(argv)
    if a.execute and not a.on_node:
        forwarded = list(sys.argv[1:] if argv is None else argv)
        if a.scene != 'pd':
            for flag, value in (('--tag', a.tag), ('--workdir', a.workdir)):
                if not any(arg == flag or arg.startswith(flag+'=') for arg in forwarded):
                    forwarded += [flag, value]
        cmd = ['srun', '--jobid='+str(a.job_id), '--overlap', '--exact',
               '--cpu-bind=none', '--input=none', '-N1', '-n1', '-c8', '-w', a.node,
               'python3', str(Path(__file__).resolve()), *forwarded, '--on-node']
        os.execvp('srun', cmd)
    work = Path(a.workdir).resolve()
    if work == ROOT or ROOT in work.parents:
        raise ValueError('Keep run output outside the immutable delivery tree')
    work.mkdir(parents=True, exist_ok=False)
    cases = []
    groups = ('raw', 'kvserve') if a.group == 'both' else (a.group,)
    if a.order == 'kvserve-first':
        groups = groups[::-1]
    for c in a.concurrency:
        for arm in groups:
            tag = f'{a.tag}-{a.scene}-c{c}-{arm}'
            cfg = dict(scene=a.scene, arm=arm, test_group=arm,
                       length=a.length, concurrency=c,
                       rounds=a.rounds, output=4 if a.scene == 'pd' else 16,
                       graph=a.graph, port=a.port, job_id=str(a.job_id or 'SET_JOB_ID'),
                       node=a.node, cards=a.cards, tag=tag, output_root=str(work),
                       workdir=str(work/tag), image=rt.IMAGE, model=rt.MODEL,
                       new_input=128 if a.scene == 'pd' else 500,
                       graph_requested=dict(decode=a.graph == 'decode', prefill=False),
                       store_tp=a.store_tp,
                       store_ip=rt.STORE_HOSTS.get(a.node) if a.store_tp else None,
                       rank_hbm_gib=12 if a.scene != 'pd' else None,
                       rank_cpu_gib=16 if a.scene == 'hbm_cpu_offload' else None,
                       raw_profile='vendor_compat_noopt',
                       lc_ingress_ms=0 if a.scene == 'hbm_cpu_offload' and c == 16 else 100 if a.scene != 'pd' else None)
            if a.scene == 'pd':
                cfg.update(decode_node=a.decode_node, decode_cards=a.decode_cards,
                           prefill_numa=a.prefill_numa, decode_numa=a.decode_numa,
                           prefill_ip=a.prefill_ip, decode_ip=a.decode_ip, pd_tp=a.pd_tp,
                           pd_ib=a.pd_ib, pd_frame_pages=256, pd_warmups=a.pd_warmups)
            cases.append(cfg)
    rt.write(work/'PLAN.json', dict(scene=a.scene, execute=a.execute, cases=cases,
             execution_order=list(groups),
             source_manifest_sha256=rt.digest(ROOT/'MANIFEST.json'),
             accuracy_verified=False, actual_graph_verified=False))
    print(json.dumps(dict(plan=str(work/'PLAN.json'), cases=len(cases), execute=a.execute), indent=2), flush=True)
    if not a.execute:
        return
    # Refuse drift before launching either arm.
    active_case = None
    completed_cases = []
    try:
        subprocess.run(['python3', ROOT/'benchmarks/verify_package.py'], check=True)
        for cfg in cases:
            active_case = cfg['tag']
            print('BEGIN', cfg['tag'], time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
            subprocess.run(['python3', ROOT/'benchmarks/common/case.py', '--config-json',
                            json.dumps(cfg, separators=(',', ':'))], check=True)
            completed_cases.append(active_case)
            print('DONE', cfg['tag'], flush=True)
        active_case = None
        if a.group == 'both':
            subprocess.run(['python3', ROOT/'benchmarks/common/compare_results.py', work], check=True)
    except BaseException:
        rt.write(work/'RUN_EXIT.json', dict(success=False, active_case=active_case,
                 completed_cases=completed_cases, error=traceback.format_exc(), accuracy_verified=False))
        raise
    rt.write(work/'RUN_EXIT.json', dict(success=True, cases=len(cases), completed_cases=completed_cases, accuracy_verified=False))
    artifact = 'COMPARISON.csv' if a.group == 'both' else 'RUN_EXIT.json'
    print('COMPARE_COMPLETE', work/artifact, flush=True)


if __name__ == '__main__':
    main()
