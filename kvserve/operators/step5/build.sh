#!/usr/bin/env bash
# The three entry points are compiled independently, using the frozen parameters.
set -euo pipefail
root=$(cd -- "$(dirname -- "$(realpath -- "$0")")" && pwd)
out=${1:-"$PWD/build-step5"}
mkdir -p -- "$out"
out=$(realpath -- "$out")
if [[ "$out" = "$root/native" ]]; then
    echo "Choose a separate build directory. The release binaries are read-only." >&2
    exit 2
fi
cc=${HIPCC:-$(command -v hipcc || echo /opt/dtk/bin/hipcc)}
[[ -x "$cc" ]] || { echo "hipcc not found. Set HIPCC to the DTK hipcc executable." >&2; exit 2; }
cd "$root/kernels"
mapfile -t flags < defines.txt
[[ ${#flags[@]} = 14 ]]
for flag in "${flags[@]}"; do [[ $flag =~ ^-DS5_[A-Z0-9_]+=[0-9]+$ ]]; done
tmp=$(mktemp -d "$out/.compile-XXXXXXXX")
trap 'rm -f -- "$tmp"/lib*.so; rmdir -- "$tmp"' EXIT
for name in mxzd4c1 pd360 pdchunk; do
    echo "Building lib$name.so (gfx936)"
    # Device-side diagnostic strings use __FILE__. Remap paths for reproducible images.
    case "$name" in
        mxzd4c1) prefix=/work ;;
        pd360)   prefix=/tmp/s5hot313 ;;
        pdchunk) prefix=/tmp/stepchunk ;;
    esac
    "$cc" "-ffile-prefix-map=$PWD/lc=$prefix/ref/kvserve/operators/source" -O3 -fPIC -shared -std=c++17 --offload-arch=gfx936 \
        -I"$PWD" -I"$PWD/compat" -I"$PWD/lc" -I"$PWD/lc/include" -I"$PWD/lc/lc-source" \
        "${flags[@]}" "$name.hip" -o "$tmp/lib$name.so"
done
for name in mxzd4c1 pd360 pdchunk; do
    mv -fT -- "$tmp/lib$name.so" "$out/lib$name.so"
    sha256sum "$out/lib$name.so"
done
