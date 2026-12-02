"""Hash-only build provenance. This does not load a library or test a device."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ('key', 'value', 'encode', 'restore', 'control')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [p for p in (ROOT / 'lc67_source').rglob('*')
             if p.is_file() and p.suffix in ('.hip', '.h', '.hpp', '.sh')]
    paths += list((ROOT / 'overlay').glob('*.py'))
    paths += [ROOT / 'start.sh', Path(__file__)]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def binaries():
    return {f'native/liblc67-{part}.so': digest(ROOT / 'native' / f'liblc67-{part}.so')
            for part in PARTS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('snapshot', 'finish', 'verify'))
    args = parser.parse_args()
    snapshot = ROOT / 'BUILD_INPUTS.json'
    receipt = ROOT / 'BUILD_RECEIPT.json'
    if args.action == 'snapshot':
        snapshot.write_text(json.dumps(sources(), indent=2), encoding='utf-8')
    elif args.action == 'finish':
        before = json.loads(snapshot.read_text(encoding='utf-8'))
        if before != sources():
            raise SystemExit('Source changed during build; receipt not issued')
        data = {'build_only': True, 'gpu_validation': 'NOT_RUN',
                'sources': before, 'binaries': binaries()}
        receipt.write_text(json.dumps(data, indent=2), encoding='utf-8')
    else:
        data = json.loads(receipt.read_text(encoding='utf-8'))
        if data['sources'] != sources() or data['binaries'] != binaries():
            raise SystemExit('LC67 source/binary mismatch: rebuild this candidate')
        print('LC67 build hashes match; this is not performance/correctness validation')


if __name__ == '__main__':
    main()
