#!/usr/bin/env bash
set -euo pipefail
work=$1
role=$2
arm=$3
run_id=$4
export KVSERVE_GPU=$5
concurrency=$6
root=$(cd "$(dirname "$0")/.." && pwd -P)
source "$root/env.sh"
[[ "$run_id" =~ ^[a-z0-9-]+$ && "$concurrency" =~ ^[12]$ ]]
[[ -r "$work/store/pd/kvserve_mooncake_connector.py" ]]
case "$role" in
  prefill) port=18660; kv_role=kv_producer; image=$KVSERVE_VLLM_IMAGE; image_id=$KVSERVE_VLLM_IMAGE_ID ;;
  decode)
    port=18661; kv_role=kv_consumer
    image=zedong/scnet-pd-stack:vllm028-kvserve-native-store-hook-20261104
    image_id=sha256:bf3eb0aa7fa8f736d1cdaf9fd8b8845e46320823cfe6c9e0162d8b4d2d1c63b2
    ;;
  *) exit 2 ;;
esac
case "$arm" in
  raw) profile=raw ;;
  kvserve) profile=hadamard-mixhq4-bitpack4 ;;
  *) exit 2 ;;
esac
[[ "$(docker image inspect -f '{{.Id}}' "$image")" == "$image_id" ]] || {
  echo "Required $role image $image ($image_id) is missing" >&2; exit 2; }
check_gpu
for p in "$port" 19660; do
  if ss -H -ltn "sport = :$p" | grep -q .; then echo "Port $p is occupied" >&2; exit 2; fi
done
config=$(printf '{"kv_connector":"KVServeMooncakeConnector","kv_connector_module_path":"kvserve_mooncake_connector","kv_role":"%s","kv_load_failure_policy":"fail","kv_connector_extra_config":{"mooncake_protocol":"tcp","num_workers":1,"kvserve_profile":"%s","kvserve_pages":64}}' "$kv_role" "$profile")
hcu=/usr/local/lib/python3.10/dist-packages/vllm_hcu/patch/platform
docker run -d --pull=never --name "kvserve-vllm-pd-$run_id-$role" \
  --label "org.kvserve.vllm-run=$run_id" --network host --ipc host --workdir /integration \
  --memory 56g --cpus 4 --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --ulimit stack=67108864:67108864 --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  --security-opt seccomp=unconfined -e ROCR_VISIBLE_DEVICES="$KVSERVE_GPU" -e HIP_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_MOONCAKE_BOOTSTRAP_PORT=19660 \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e PYTHONPATH=/integration:/library -e PYTHONDONTWRITEBYTECODE=1 \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$KVSERVE_MODEL_DIR:/model:ro" -v "$work/store/pd:/integration:ro" \
  -v "$work/store:/library:ro" -v "$work/store/kvserve_v1:/src/kvserve_v1:ro" \
  -v "$work/store/native:/native:ro" \
  -v "$work/store/pd/hcu_compat/__init__.py:$hcu/__init__.py:ro" \
  -v "$work/store/pd/hcu_compat/framework_opt/patch_kv_connector_utils.py:$hcu/framework_opt/patch_kv_connector_utils.py:ro" \
  -v "$work/store/pd/hcu_compat/framework_opt/_common.py:$hcu/framework_opt/_common.py:ro" \
  --entrypoint vllm "$image" serve /model --host 0.0.0.0 --port "$port" \
  --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 \
  --distributed-executor-backend uni --max-model-len 4096 --max-num-seqs "$concurrency" \
  --max-num-batched-tokens 4096 --kv-cache-memory-bytes 6442450944 \
  --enforce-eager --trust-remote-code --kv-transfer-config "$config"
