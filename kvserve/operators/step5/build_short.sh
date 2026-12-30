#!/usr/bin/env bash
# Optional W27 and h88 lossless short-code pass for 128K history.
set -euo pipefail
root=$(cd -- "$(dirname -- "$(realpath -- "$0")")" && pwd)
out=${1:-"$PWD/build-step5"}
mkdir -p -- "$out"
out=$(realpath -- "$out")
if [[ "$out" = "$root/native" ]]; then
    echo "Use a separate build directory." >&2
    exit 2
fi
cc=${HIPCC:-$(command -v hipcc || echo /opt/dtk/bin/hipcc)}
[[ -x "$cc" ]] || { echo "DTK hipcc is required" >&2; exit 2; }
inc=$(python3 -c 'import sys,sysconfig;sys.exit("requires Python 3.12 headers") if sys.version_info[:2] != (3,12) else print(sysconfig.get_paths()["include"])')
tmp=$(mktemp -d "$out/.short-XXXXXXXX")
trap 'rm -f -- "$tmp"/{lib*.so,pack86.cpp,pack86.o,lc78.hip,squeeze.hip}; rmdir -- "$tmp"' EXIT
cp -- "$root"/kernels/{lc78.hip,squeeze.hip} "$tmp/"
cp -- "$root/kernels/pack86.hip" "$tmp/pack86.cpp"
cd "$tmp"
"$cc" -O3 -fPIC -shared -std=c++17 --offload-arch=gfx936 squeeze.hip -o libsqueeze.so
g++ -std=c++17 -O3 -I"$inc" -fPIC -c pack86.cpp -o pack86.o
"$cc" -std=c++17 -O3 --offload-arch=gfx936 -fPIC -shared lc78.hip -Wl,pack86.o -o liblc78.so
for name in libsqueeze.so liblc78.so; do
    mv -fT -- "$tmp/$name" "$out/$name"
    sha256sum "$out/$name"
done
