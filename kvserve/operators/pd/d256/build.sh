#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    printf 'Usage: %s NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

src="$(cd "$(dirname "$0")" && pwd)"
lc="$(cd "$src/../../lc67" && pwd)"
hipcc="$(command -v hipcc || printf '%s\n' /opt/dtk/bin/hipcc)"
test -x "$hipcc"
mkdir -- "$1"
out="$(cd "$1" && pwd)"

build() {
    local library="$1"
    shift
    local sources=()
    for name in "$@"; do
        sources+=("$src/$name")
    done
    "$hipcc" -O3 -std=c++17 -fPIC -shared --offload-arch=gfx936 \
        -I"$lc" -I"$lc/include" -I"$lc/lc-source" \
        "${sources[@]}" -o "$out/$library" >"$out/$library.build.log" 2>&1
}

build libqwen-fused-page-base.so fused-page-base.hip
build libqwen-pair.so encode.hip encode-completion.hip
build libqwen-restore.so restore.hip
(cd "$out" && sha256sum ./*.so > SHA256SUMS)
