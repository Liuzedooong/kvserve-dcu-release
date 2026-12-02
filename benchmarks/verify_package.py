#!/usr/bin/env python3
"""Verify exact source/binary hashes and forbid accidental RAW overlay drift."""
from pathlib import Path
import hashlib
import json
import os
import argparse

ROOT = Path(__file__).resolve().parents[1]
if os.name == 'nt' and not str(ROOT).startswith('\\\\?\\'):
    ROOT = Path('\\\\?\\'+str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', action='store_true', help='Also stream-verify the large Docker archive.')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for rel, target in manifest.get('symlinks', {}).items():
        alias = ROOT / rel
        assert alias.is_symlink() and os.readlink(alias) == target and alias.resolve().is_relative_to(ROOT), rel
    for rel, sha in manifest['files'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == sha, rel
    allowed = set(manifest['files']) | set(manifest.get('external_artifacts', {})) | {'MANIFEST.json'}
    unexpected = []
    for directory, subdirs, files in os.walk(ROOT):
        subdirs[:] = [name for name in subdirs if name not in ('.git', '__pycache__')]
        for name in files:
            rel = (Path(directory) / name).relative_to(ROOT).as_posix()
            if rel not in allowed:
                unexpected.append(rel)
    assert not unexpected, ('Unlisted delivery files', unexpected[:20])
    for name in ('kvserve/adapters/raw_store', 'sglang/raw_compat'):
        folder = ROOT/name
        m = json.loads((folder/'MANIFEST.json').read_text())
        for rel, sha in m['files'].items():
            assert hashlib.sha256((folder/rel).read_bytes()).hexdigest() == sha, rel
    assert manifest['image'] == 'sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5'
    if args.images:
        for rel, info in manifest.get('external_artifacts', {}).items():
            digest = hashlib.sha256()
            with (ROOT/rel).open('rb') as f:
                for chunk in iter(lambda:f.read(8<<20), b''):
                    digest.update(chunk)
            assert digest.hexdigest() == info['sha256'], rel
    print(json.dumps(dict(passed=True, files=len(manifest['files']),
                         image=manifest['image'], image_archive_verified=args.images,
                         gpu_benchmark_started=False)))


if __name__ == '__main__':
    main()
