#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ops=$(cd -- "$here/.." && pwd)
out=${1:?New absolute output directory required}
[[ $out == /* && ! -e $out ]] || { echo 'Output must be a new absolute directory' >&2; exit 2; }
mkdir -p -- "$out"
hipcc=${HIPCC:-$(command -v hipcc || echo /opt/dtk/bin/hipcc)}
common=(-O3 -std=c++17 -fPIC -shared --offload-arch=gfx936
  -I"$ops/pd/packet127/source" -I"$ops/lc67" -I"$ops/lc67/include" -I"$ops/lc67/lc-source")
for part in keycompare vcompare; do
  "$hipcc" "${common[@]}" "$here/$part.hip" -o "$out/libmain153-$part.so" > "$out/$part.build.log" 2>&1
done
restore=(-DPACKET_MODE=1 -DLUT_KEY=1 -DLUT_VALUE=1 -DREGISTER_VALUE=1
  -DFRAME_SCAN=1 -DINGRESS_MODE=1 -DLC_LAYOUT=1 -DRESTORE_ORDER=2 -DREGISTER_KEY=1 -DRESTORE_OCC=3)
"$hipcc" "${common[@]}" "${restore[@]}" "$here/compact140.hip" -o "$out/libmain140-compact3.so" > "$out/restore.build.log" 2>&1
"$hipcc" "${common[@]}" "$here/qpack133.hip" -o "$out/libtransfer133-qpack.so" > "$out/qpack.build.log" 2>&1
(cd -- "$out" && sha256sum *.so > SHA256SUMS)
echo 'Built private candidates only. Published measured libraries were not replaced; GPU validation is still required.'
