#!/usr/bin/env bash
# Single-budget BF16 HBM prefix-cache baseline using vLLM's own eviction.
set -euo pipefail
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
: "${RUN_TAG:?fresh unique tag}"
[[ "$RUN_TAG" =~ ^[a-z0-9-]+$ ]]
work=$(cd "$(dirname "$0")/.." && pwd -P)
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
model=/public/share/rogon_admin/models/Qwen3-8B
port=${PORT:-18460}
name="kvserve-hbm-raw-$RUN_TAG-983290"
budget=${TOTAL_HBM_BYTES:-25769803776}
[[ "$budget" =~ ^[0-9]+$ && "$budget" -ge 1073741824 ]]
[[ -r "$model/config.json" && -r "$work/hbm_capacity/sitecustomize.py" ]]
docker image inspect "$image" >/dev/null
if docker inspect "$name" >/dev/null 2>&1; then
  echo "container already exists: $name" >&2; exit 2
fi
if ss -ltn "sport = :$port" | sed 1d | grep -q .; then exit 2; fi
/usr/local/hyhal/bin/hy-smi | awk '$1 == 4 {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'
for suffix in scheduler memory; do
  [[ ! -e "$work/hbm_capacity/$RUN_TAG-$suffix.jsonl" ]] || exit 2
done
docker run -d --name "$name" --restart=no --network host --ipc host \
  --label scnet.job=983290 --label scnet.role=hbm-budget-bf16 \
  --memory=90g --memory-swap=90g --cpus=16 --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$model:/models/qwen:ro" -v "$work:/work" \
  -e ROCR_VISIBLE_DEVICES=4 -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/work/hbm_capacity -e PYTHONDONTWRITEBYTECODE=1 \
  -e HBM_SCHED_EVENTS="/work/hbm_capacity/$RUN_TAG-scheduler.jsonl" \
  -e HBM_MEMORY_EVENTS="/work/hbm_capacity/$RUN_TAG-memory.jsonl" \
  --entrypoint /bin/bash "$image" -lc \
  "exec vllm serve /models/qwen --host 0.0.0.0 --port $port --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend uni --max-model-len 40960 --max-num-seqs ${MAX_NUM_SEQS:-8} --max-num-batched-tokens 32768 --kv-cache-memory-bytes $budget --enable-prefix-caching --enable-prompt-tokens-details --enforce-eager --trust-remote-code"
