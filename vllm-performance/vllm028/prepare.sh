#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$root/env.sh"
workdir=${1:?Fresh absolute work directory is required}
kit=${KVSERVE_STORE_HANDOFF_DIR:-/public/share/rogon_admin/vllm-performance-dependencies}
team_operators="$root/../kvserve/operators/team/operators"
if [[ ! -f "$team_operators/build_runtime.py" ]]; then
  team_operators=/public/share/rogon_admin/KVServe_DCU_Release/kvserve/operators/team/operators
fi
operators=${KVSERVE_OPERATORS_ROOT:-$team_operators}
archive=KVServe_vLLM_Mooncake_INT4_Handoff_20261117.tar.gz
operator_sources=(
  build_runtime.py p0_hip/bindings.cpp p0_hip/block_io.cu p0_hip/hadamard.cu
  p0_hip/mixhq.cu p1/bitpack/bitpack4.hip p1/bitunpack/p1_decode.hip
)
for source_file in "${operator_sources[@]}"; do
  [[ -r "$operators/$source_file" ]] || {
    echo "Missing shared operator source: $operators/$source_file" >&2; exit 2; }
done
(cd "$kit" && printf '%s  %s\n' \
  9dbe8b0eeea951ad998b78dcc88168316373c9e0cee3ffd8c2bf23e44e847557 "$archive" | sha256sum -c -)
check_image
python3 - "$KVSERVE_MODEL_DIR/config.json" <<'PY'
import json
from pathlib import Path
import sys
config = json.loads(Path(sys.argv[1]).read_text())
expected = {
    "architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 36,
    "num_key_value_heads": 8, "head_dim": 128, "torch_dtype": "bfloat16",
}
invalid = {key: config.get(key) for key, value in expected.items() if config.get(key) != value}
if invalid:
    raise SystemExit(f"Expected Qwen3-8B BF16 for this benchmark, got {invalid}")
PY

mkdir -m 750 -- "$workdir" || { echo 'Choose a fresh work directory with an existing parent' >&2; exit 2; }
workdir=$(cd "$workdir" && pwd -P)
stage="$workdir/.prepare"
mkdir -p "$stage/store" "$stage/operator-source" "$stage/store/native"
trap 'rm -rf -- "$stage"' EXIT
tar -xzf "$kit/$archive" --strip-components=1 -C "$stage/store"
(cd "$stage/store" && sha256sum -c SHA256SUMS >/dev/null)
cp -R "$root/store_base/." "$stage/store/"
cp -R "$root/src/kvserve_v1" "$stage/store/"
cp "$root/env.sh" "$stage/store/"
# Build from the same source used by the operator kit. Snapshot only the
# compiled inputs so concurrent updates to the shared directory can't mix files.
for source_file in "${operator_sources[@]}"; do
  mkdir -p "$(dirname "$stage/operator-source/$source_file")"
  cp "$operators/$source_file" "$stage/operator-source/$source_file"
done
(cd "$stage/operator-source" && sha256sum "${operator_sources[@]}") > "$stage/operator-sources.sha256"
# Use container-local compiler scratch and stream only the final binaries
# back. This also works with SCNet's read-only mounts for shared source.
docker run --rm --pull=never --network none --memory 12g --cpus 4 \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$stage/operator-source:/operators:ro" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e MAX_JOBS=2 \
  --entrypoint /bin/bash "$KVSERVE_VLLM_IMAGE" -ec \
  'python3 /operators/build_runtime.py --out /tmp/ops >&2; cd /tmp/ops; tar -cf - ./*.so' \
  | tar -xf - -C "$stage/store/native"
compgen -G "$stage/store/native/kvserve_dcu_p0_hip_ops*.so" >/dev/null
[[ -r "$stage/store/native/libkvserve_dcu_p1_bitpack4.so" ]]
(cd "$stage/store/native" && sha256sum ./*.so) > "$stage/operator-binaries.sha256"

native="$stage/store/kvserve_v1/compression/runtime/dcu/operators"
docker run --rm --pull=never --network none --memory 512m --cpus 1 \
  --user "$(id -u):$(id -g)" --volume "$native:/build:ro" --workdir /build \
  -e HOME=/tmp --entrypoint /bin/bash "$KVSERVE_VLLM_IMAGE" -ec \
  'python3 setup.py build_ext --build-temp /tmp/native-temp --build-lib /tmp/native-lib >&2; cd /tmp/native-lib; tar -cf - ./scnet_native_submit*.so' \
  | tar -xf - -C "$native"
python3 "$root/vllm028/patch_store.py" "$stage/store/mooncake_adapter/store_adapter.py"
mkdir -p "$stage/store/pd"
cp "$root/vllm028/pd.py" "$stage/store/pd/kvserve_vllm_pd.py"
cp -R "$root/vllm028/hcu_compat" "$stage/store/pd/"
docker run --rm --pull=never --network none --memory 128m --cpus 1 \
  --entrypoint cat "$KVSERVE_VLLM_IMAGE" \
  /usr/local/lib/python3.10/dist-packages/vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py \
  > "$stage/mooncake_base.py"
python3 "$root/vllm028/patch_connector.py" "$stage/mooncake_base.py" "$stage/store/pd/kvserve_mooncake_connector.py"
cp "$stage/operator-sources.sha256" "$stage/operator-binaries.sha256" "$workdir/"
printf '%s\n' "$operators" > "$workdir/operator-source-root.txt"
mv "$stage/store" "$workdir/store"
touch "$workdir/prepare.ok"
