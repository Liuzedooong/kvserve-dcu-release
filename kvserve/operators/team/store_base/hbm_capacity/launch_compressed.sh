#!/usr/bin/env bash
# One HBM compressed residency pool + BF16 model working set, LRU only.
set -euo pipefail
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
: "${RUN_TAG:?fresh unique tag}"
[[ "$RUN_TAG" =~ ^[a-z0-9-]+$ ]]
work=$(cd "$(dirname "$0")/.." && pwd -P)
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
model=/public/share/rogon_admin/models/Qwen3-8B
profile=${KVSERVE_PROFILE:-int4-g128}
case "$profile" in
 int4-g128|int8-g128|mixhq4-bitpack4|hadamard-mixhq4-bitpack4) ;;
 *) echo "Unsupported KVServe HBM codec" >&2; exit 2 ;;
esac
port=${PORT:-18460}
name="kvserve-hbm-compressed-$RUN_TAG-983290"
budget=${TOTAL_HBM_BYTES:-25769803776}
active=${ACTIVE_KV_BYTES:-12884901888}
batch=${HBM_BATCH_SIZE:-8}
[[ "$budget" =~ ^[0-9]+$ && "$active" =~ ^[0-9]+$ && "$batch" =~ ^[0-9]+$ ]]
[[ "$active" -lt "$budget" && "$batch" -ge 1 && "$batch" -le 16 ]] || exit 2
[[ -r "$model/config.json" && -r "$work/hbm_capacity/unified_store.py" && -r "$work/kvserve_v1/compression/runtime/dcu/profiles.py" ]]
if [[ "$profile" == *mixhq* ]]; then
  compgen -G "$work/native/kvserve_dcu_p0_hip_ops*.so" >/dev/null || exit 2
  [[ -r "$work/native/libkvserve_dcu_p1_bitpack4.so" ]] || exit 2
fi
if docker inspect "$name" >/dev/null 2>&1; then
  echo "container already exists: $name" >&2; exit 2
fi
if ss -ltn "sport = :$port" | sed 1d | grep -q .; then exit 2; fi
/usr/local/hyhal/bin/hy-smi | awk '$1 == 4 {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'
for suffix in scheduler memory events; do
  [[ ! -e "$work/hbm_capacity/$RUN_TAG-$suffix.jsonl" ]] || exit 2
done
config=$(RUN_TAG="$RUN_TAG" TOTAL_HBM_BYTES="$budget" PROFILE="$profile" HBM_BATCH_SIZE="$batch" python3 - <<'PY'
import os,json
print(json.dumps({"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both",
  "kv_load_failure_policy":"recompute","kv_connector_extra_config":{
    "cache_prefix":"hbm-compressed-v1-"+os.environ['PROFILE']+"-"+os.environ['RUN_TAG'],
    "store_adapter_module_path":"unified_store","lookup_async":False,"load_async":True,
    "hbm_cache":{"operator_profile":os.environ['PROFILE'],
                 "total_hbm_budget_bytes":int(os.environ['TOTAL_HBM_BYTES']),
                 "metadata_reserve_bytes":67108864,
                 "descriptor_batch_size":int(os.environ['HBM_BATCH_SIZE']),
                 "event_log":"/work/hbm_capacity/"+os.environ['RUN_TAG']+"-events.jsonl"}}}))
PY
)
docker run -d --name "$name" --restart=no --network host --ipc host \
  --label scnet.job=983290 --label scnet.role=single-budget-hbm-lru \
  --memory=90g --memory-swap=90g --cpus=16 --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$model:/models/qwen:ro" -v "$work:/work" \
  -v "$work/kvserve_v1:/src/kvserve_v1:ro" -v "$work/native:/native:ro" \
  -v "$work/vllm_compat/worker.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:ro" \
  -v "$work/vllm_compat/adapter.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/adapter.py:ro" \
  -e ROCR_VISIBLE_DEVICES=4 -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/work/hbm_capacity:/work -e PYTHONDONTWRITEBYTECODE=1 \
  -e HBM_SCHED_EVENTS="/work/hbm_capacity/$RUN_TAG-scheduler.jsonl" \
  -e HBM_MEMORY_EVENTS="/work/hbm_capacity/$RUN_TAG-memory.jsonl" \
  -e MOONCAKE_CONFIG_PATH=/work/hbm_capacity/mooncake.json -e KV_TRANSFER_CONFIG="$config" \
  --entrypoint /bin/bash "$image" -lc \
  "exec vllm serve /models/qwen --host 0.0.0.0 --port $port --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend uni --max-model-len 40960 --max-num-seqs ${MAX_NUM_SEQS:-8} --max-num-batched-tokens 32768 --kv-cache-memory-bytes $active --enable-prefix-caching --enable-prompt-tokens-details --enforce-eager --trust-remote-code --kv-transfer-config \"\$KV_TRANSFER_CONFIG\""
