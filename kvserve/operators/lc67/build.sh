#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd .. && pwd)
python3 "$root/build_receipt.py" snapshot
hipcc=$(command -v hipcc || echo /opt/dtk/bin/hipcc)
for pair in 'page_encode.hip liblc67-encode.so' 'page_restore.hip liblc67-restore.so' 'page_control.hip liblc67-control.so'; do
 read -r src dst <<< "$pair"
 "$hipcc" -O3 -std=c++17 -pthread -fPIC -shared --offload-arch=gfx936 -Iinclude -Ilc-source "$src" -o "$root/native/$dst.building" > "$dst.build.log" 2>&1
 mv -- "$root/native/$dst.building" "$root/native/$dst"
 echo "BUILT $dst"
done
python3 "$root/build_receipt.py" finish
