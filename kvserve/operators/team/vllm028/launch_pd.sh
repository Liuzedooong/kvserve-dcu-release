#!/usr/bin/env bash
set -euo pipefail
role=${1:?prefill or decode}
tag=${2:?unique test tag}
mode=${3:-int4}
[[ "$tag" =~ ^[a-z0-9-]+$ && "${SLURM_JOB_ID:-}" == 983290 ]]
[[ "$mode" == int4 || "$mode" == int8 || "$mode" == raw || "$mode" == mixhq4 || "$mode" == mixhq4plain ]]
root=$(cd "$(dirname "$0")/.." && pwd -P)
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
site=/usr/local/lib/python3.10/dist-packages
connector=/integration/kvserve_mooncake_connector.py
hcu="$site/vllm_hcu/patch/platform"
fix="$root/vllm028/hcu_compat"
case "$role" in
    prefill) expected=f14r2n18; port=18660; kv_role=kv_producer ;;
    decode) expected=f14r2n19; port=18661; kv_role=kv_consumer; image=zedong/scnet-pd-stack:vllm028-kvserve-native-store-hook-20261104 ;;
    *) exit 2 ;;
esac
[[ "$(hostname -s)" == "$expected" ]]
gpu=5
/usr/local/hyhal/bin/hy-smi | awk -v card="$gpu" '$1 == card {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'
for p in "$port" 19660; do
    if ss -ltn "sport = :$p" | sed 1d | grep -q .; then echo "busy port $p"; exit 2; fi
done
if [[ "$mode" == mixhq4 || "$mode" == mixhq4plain ]]; then
  compgen -G "$root/run/native/kvserve_dcu_p0_hip_ops*.so" >/dev/null || {
    echo "Build composable P0/P1 HIP operators using vllm028/prepare.sh" >&2; exit 2; }
  [[ -r "$root/run/native/libkvserve_dcu_p1_bitpack4.so" ]] || {
    echo "Missing P1 BitPack/Unpack library" >&2; exit 2; }
fi
name="codex-kvsruntime-$tag-$role"
if docker inspect "$name" >/dev/null 2>&1; then exit 2; fi
mkdir -p "$root/run/$tag"
overlays=(
    -v "$root/run/mooncake_connector.py:$connector:ro"
    -v "$root/vllm028/pd.py:/integration/kvserve_vllm_pd.py:ro"
    -v "$root/src:/library:ro"
    -v "$root/src/kvserve_v1:/src/kvserve_v1:ro"
    -v "$root/run/native:/native:ro"
    -v "$fix/__init__.py:$hcu/__init__.py:ro"
    -v "$fix/framework_opt/patch_kv_connector_utils.py:$hcu/framework_opt/patch_kv_connector_utils.py:ro"
    -v "$fix/framework_opt/_common.py:$hcu/framework_opt/_common.py:ro"
)
case "$mode" in
  raw) profile=raw ;;
  int4|int8) profile="${mode}-g128" ;;
  mixhq4) profile=hadamard-mixhq4-bitpack4 ;;
  mixhq4plain) profile=mixhq4-bitpack4 ;;
esac
config="{\"kv_connector\":\"KVServeMooncakeConnector\",\"kv_connector_module_path\":\"kvserve_mooncake_connector\",\"kv_role\":\"$kv_role\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"tcp\",\"num_workers\":1,\"kvserve_profile\":\"$profile\",\"kvserve_pages\":64}}"
docker run -d --pull=never --name "$name" --network host --ipc host --workdir /integration --memory 56g --cpus 4   --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864   --device /dev/kfd --device /dev/mkfd --device /dev/dri --security-opt seccomp=unconfined   -e ROCR_VISIBLE_DEVICES="$gpu" -e HIP_VISIBLE_DEVICES=0   -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_MOONCAKE_BOOTSTRAP_PORT=19660   -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1   -e PYTHONPATH=/integration:/library -e PYTHONDONTWRITEBYTECODE=1   -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro   -v /public/share/rogon_admin/models/Qwen3-8B:/model:ro "${overlays[@]}"   --entrypoint vllm "$image" serve /model --host 0.0.0.0 --port "$port"   --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1   --distributed-executor-backend uni --max-model-len 4096 --max-num-seqs 1   --max-num-batched-tokens 4096 --kv-cache-memory-bytes 6442450944   --enforce-eager --trust-remote-code --kv-transfer-config "$config"
