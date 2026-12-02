#!/usr/bin/env bash
set -euo pipefail

# Called by the GPU owner in the existing Slurm allocation; never alters job
# 983290 or any other container. RUN_TAG gives every attempt fresh evidence.
: "${RUN_TAG:?set a fresh RUN_TAG, e.g. smoke1}"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
work=$(cd "$(dirname "$0")/.." && pwd -P)
compat="$work/vllm_compat"
model=/public/share/rogon_admin/models/Qwen3-8B
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
name="codex-int4-gpul2-${RUN_TAG}-983290"
port=${PORT:-18460}
total=${TOTAL_KV_BYTES:-12884901888}
active=${ACTIVE_KV_BYTES:-6442450944}
backend=${L2_ENCODE_BACKEND:-original}
restore=${L2_RESTORE_BACKEND:-original}
matched=${L2_MATCHED_WORKSPACE:-0}
sources=$work
container_sources=/work
if [[ -n "${L2_SOURCE_SNAPSHOT:-}" ]]; then
  [[ "$L2_SOURCE_SNAPSHOT" =~ ^[a-z0-9-]+$ ]]
  sources="$work/runner/$L2_SOURCE_SNAPSHOT"
  container_sources="/work/runner/$L2_SOURCE_SNAPSHOT"
fi
[[ "$backend" == original || "$backend" == fused ]]
[[ "$matched" == 0 || "$matched" == 1 ]]
[[ "$backend" == original || "$matched" == 1 ]]
if [[ "$matched" == 1 ]]; then
  batch=${L2_BATCH_SIZE:-16}
else
  batch=${L2_BATCH_SIZE:-32}
fi
[[ "$batch" =~ ^[0-9]+$ && "$batch" -gt 0 ]]
if [[ "$matched" == 1 && "$batch" -gt 16 ]]; then
  echo 'matched workspace supports batches of at most 16' >&2; exit 2
fi
eventfile="$work/gpu_l2/${RUN_TAG}-l2.jsonl"
schedfile="$work/gpu_l2/${RUN_TAG}-scheduler.jsonl"
memoryfile="$work/gpu_l2/${RUN_TAG}-memory.jsonl"
[[ -r "$model/config.json" && -r "$sources/gpu_l2/gpu_l2_adapter.py" && \
   -r "$work/gpu_l2/gather_scatter.py" && -r "$work/gpu_l2/sitecustomize.py" && \
   -r "$work/kernel/int4_codec.py" && -r "$work/gpu_l2/mooncake.json" && \
   -r "$compat/worker.py" && -r "$compat/adapter.py" ]]
if [[ "$matched" == 1 ]]; then
  [[ -r "$sources/gpu_l2/compact_scatter.py" && -r "$sources/kernel/mooncake_fused_encode.py" ]]
fi
if [[ "$backend" == fused ]]; then
  compgen -G "$work/mooncake_adapter/native_submit/scnet_native_submit.cpython-310-*.so" >/dev/null
fi
[[ ! -e "$eventfile" && ! -e "$schedfile" && ! -e "$memoryfile" ]] || { echo 'event file exists; choose another RUN_TAG' >&2; exit 2; }
docker image inspect "$image" >/dev/null
[[ "$(docker image inspect -f '{{.Id}}' "$image")" == "sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f" ]]
(cd "$compat" && sha256sum -c SHA256SUMS)
if docker inspect "$name" >/dev/null 2>&1; then echo "container exists: $name" >&2; exit 2; fi
if ss -ltn "sport = :$port" | sed 1d | grep -q .; then echo "port busy: $port" >&2; exit 2; fi
if ! /usr/local/hyhal/bin/hy-smi | awk '$1 == 4 {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'; then
  echo 'physical HCU 4 is busy; refusing to start' >&2; exit 2
fi

config=$(RUN_TAG="$RUN_TAG" TOTAL_KV_BYTES="$total" L2_ENCODE_BACKEND="$backend" L2_RESTORE_BACKEND="$restore" L2_LEASE_MODE="${L2_LEASE_MODE:-serial}" L2_NO_EVICT="${L2_NO_EVICT:-0}" \
  L2_MATCHED_WORKSPACE="$matched" L2_BATCH_SIZE="$batch" python3 - <<'PY'
import json, os
print(json.dumps({"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both",
  "kv_load_failure_policy": "recompute", "kv_connector_extra_config": {
    "cache_prefix": "int4-gpu-l2-" + os.environ["RUN_TAG"],
    "store_adapter_module_path": "gpu_l2_adapter", "load_async": True, "lookup_async": False,
    "gpu_l2": {"format": "int4", "serial_requests": os.environ["L2_LEASE_MODE"] == "serial",
      "lease_mode": os.environ["L2_LEASE_MODE"],
      "concurrent_no_evict": os.environ["L2_NO_EVICT"] == "1",
      "total_kv_budget_bytes": int(os.environ["TOTAL_KV_BYTES"]),
      "metadata_reserve_bytes": 67108864,
      "descriptor_batch_size": int(os.environ["L2_BATCH_SIZE"]),
      "encode_backend": os.environ["L2_ENCODE_BACKEND"],
      "restore_backend": os.environ["L2_RESTORE_BACKEND"],
      "matched_fused_workspace": os.environ["L2_MATCHED_WORKSPACE"] == "1",
      "event_log": "/work/gpu_l2/" + os.environ["RUN_TAG"] + "-l2.jsonl"}}}))
PY
)

docker run -d --name "$name" --restart=no --network host --ipc host \
  --label scnet.job=983290 --label scnet.role=int4-gpu-l2 \
  --memory=90g --memory-swap=90g --cpus=16 --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$model:/models/qwen:ro" -v "$work:/work" \
  -v "$compat/worker.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:ro" \
  -v "$compat/adapter.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/adapter.py:ro" \
  -e ROCR_VISIBLE_DEVICES=4 -e HIP_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH="$container_sources/gpu_l2:/work/gpu_l2:$container_sources/kernel:/work/kernel:/work/mooncake_adapter/native_submit" \
  -e GPU_L2_SCHED_EVENTS="/work/gpu_l2/${RUN_TAG}-scheduler.jsonl" \
  -e GPU_L2_MEMORY_EVENTS="/work/gpu_l2/${RUN_TAG}-memory.jsonl" \
  -e MOONCAKE_CONFIG_PATH=/work/gpu_l2/mooncake.json -e KV_TRANSFER_CONFIG="$config" \
  -e TRITON_CACHE_DIR="/tmp/triton-int4-gpul2-${RUN_TAG}" \
  --entrypoint /bin/bash "$image" -lc \
  "exec vllm serve /models/qwen --host 0.0.0.0 --port $port --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend uni --max-model-len 40960 --max-num-seqs ${MAX_NUM_SEQS:-4} --max-num-batched-tokens 32768 --gpu-memory-utilization 0.80 --kv-cache-memory-bytes=$active --enable-prefix-caching --enable-prompt-tokens-details --enforce-eager --trust-remote-code --kv-transfer-config \"\$KV_TRANSFER_CONFIG\""
