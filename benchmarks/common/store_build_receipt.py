"""Hash-only build provenance. This does not load a library or test a device."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIBRARIES = ('native/build_p0/kvserve_dcu_p0_hip_ops.so', 'native/kvserve_dcu_p0_hip_ops.so', 'native/libcodec-native-wait.so', 'native/libdescriptor-fast.so', 'native/libfp8-packet-1.so', 'native/libfp8-qsa-wave.so', 'native/libfp8-restore-value-precision-2.so', 'native/libfp8-value-lc-optional.so', 'native/libgdn130.so', 'native/libkvserve_dcu_p1_bitpack4.so', 'native/libkvserve_uring_io.so', 'native/liblc67-control.so', 'native/liblc67-encode.so', 'native/liblc67-headmix-encode-direct.so', 'native/liblc67-headmix-encode.so', 'native/liblc67-headmix-key.so', 'native/liblc67-headmix-restore.so', 'native/liblc67-headmix-value.so', 'native/liblc67-restore.so', 'native/libmain140-compact3.so', 'native/libmain153-keycompare.so', 'native/libmain153-vcompare.so', 'native/libpage-control-batch-1.so', 'native/libpage-control-eventnode.so', 'native/libqwen-fused-page-base.so', 'native/libstorage-group153.so', 'native/libtransfer133-qpack.so')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [p for p in (ROOT / 'lc67_source').rglob('*')
             if p.is_file() and p.suffix in ('.hip', '.h', '.hpp', '.sh')]
    paths += list((ROOT / 'overlay').glob('*.py'))
    paths += [ROOT / 'start.sh', Path(__file__)]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def binaries():
    return {name: digest(ROOT / name) for name in LIBRARIES}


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
