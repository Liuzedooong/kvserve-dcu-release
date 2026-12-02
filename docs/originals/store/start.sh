#!/bin/bash
set -euo pipefail
cd "$1"
scene="$2"
arm="$3"
concurrency="$4"
port="${KVSERVE_PORT:-18888}"
# Authorized TP4 LC experiment; each rank budget remains 12 GiB.
# A build receipt prevents loading the previous, incompatible LC shared objects.
if [[ "$arm" == composed ]]; then
 python3 "$PWD/build_receipt.py" verify
fi
if [[ "$scene" == ssd && "$arm" == raw ]]; then
    export KVSERVE_SSD_READERS="${KVSERVE_RAW_SSD_READERS:-4}"
    export KVSERVE_NUMA_TRANSPORT="${KVSERVE_RAW_NUMA_TRANSPORT:-local}"
fi
run_tag="${5:-ssd-tuned-$scene-$arm-c$concurrency}"
# Per-arm profiles explicitly requested by the user.
export KVSERVE_SSD_DEPTH=2
export KVSERVE_NATIVE_RECYCLE_ASYNC=0
if [[ "$arm" == raw ]]; then
 export KVSERVE_HC_DYNAMIC=0 KVSERVE_QSA_SAFE_SCATTER=0
 export KVSERVE_CODE_ROOT="$PWD/raw_baseline"
 export KVSERVE_SSD_KV_WIDTH=8 KVSERVE_NATIVE_READERS=2 KVSERVE_NATIVE_KV_DEPTH=2
 export KVSERVE_NUMA_TRANSPORT=off KVSERVE_SSD_READERS=2
elif [[ "$arm" == int4 ]]; then
 export KVSERVE_SSD_KV_WIDTH=64 KVSERVE_NATIVE_READERS=4 KVSERVE_NATIVE_KV_DEPTH=4
else
 export KVSERVE_SSD_KV_WIDTH=32 KVSERVE_NATIVE_READERS=4 KVSERVE_NATIVE_KV_DEPTH=4
 export KVSERVE_CODE_ROOT="$PWD"
 export KVSERVE_COMPOSED_CODEC="${KVSERVE_COMPARE_CODEC:-lc67}"
 export KVSERVE_NUMA_TRANSPORT="${KVSERVE_LC67_NUMA_TRANSPORT:-local}"
fi
case "$scene" in ssd|hbm) ;; *) exit 2;; esac
case "$arm" in raw|int4|int8|mixhq|composed) ;; *) exit 2;; esac
case "$concurrency" in 8|16) ;; *) exit 2;; esac
case "${KVSERVE_SSD_DEPTH:-2}" in 2|3|4) ;; *) echo 'SSD depth must be 2..4' >&2; exit 2;; esac
[[ "$(hostname -s)" == "${KVSERVE_BENEFIT_NODE:-f14r2n18}" && "$SLURM_JOB_ID" == 983290 ]]
image=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5
model=/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp
name="zedong-q38-lcfull-$run_tag"
pkg=/usr/local/lib/python3.10/dist-packages/sglang/srt/mem_cache
tag="$run_tag"
code_dir=$(mktemp -d "/dev/shm/zedong-q38-lcfull-code-$tag-XXXXXXXX")
source_root="${KVSERVE_CODE_ROOT:-$PWD}"
cp "$source_root/overlay/"*.py "$source_root/overlay/"*.so "$code_dir/"
mkdir "$code_dir/native"
if compgen -G "$source_root/native/*.so" > /dev/null; then cp "$source_root/native/"*.so "$code_dir/native/"; fi
chmod 755 "$code_dir"
chmod 644 "$code_dir/"*.py "$code_dir/"*.so
printf '%s\n' "$code_dir" > "$tag.code-path.txt"
(cd "$code_dir" && sha256sum *.py *.so native/*.so 2>/dev/null) > "$tag.code-SHA256SUMS"
# Preserve the original model scheduling unless a validated prefetch profile
# explicitly selects FCFS. Enabling a transport optimization must not silently
# change the scheduler for RAW or HBM configurations.
schedule_policy="${KVSERVE_SCHEDULE_POLICY:-fcfs}"
case "$schedule_policy" in lpm|fcfs) ;; *) printf 'Unsupported schedule policy\n' >&2;exit 2;; esac
flags=(--schedule-policy "$schedule_policy")
if [[ "${KVSERVE_PREFILL_GRAPH:-0}" == 1 ]];then
 read -ra prefill_buckets <<< "${KVSERVE_PREFILL_BUCKETS:-500}"
 flags+=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill "${prefill_buckets[@]}")
fi
mkdir -p "$PWD/control-$run_tag"
mounts=(-v "$PWD/control-$run_tag:/control:ro" -e KVSERVE_BENEFIT_SCENE="$scene" -e KVSERVE_BENEFIT_ARM="$arm" -v "$code_dir/registry.py:$pkg/registry.py:ro")
# Original opt75 queue cap is applied only to the LC candidate process.
# RAW frozen baseline and the existing INT4 arm receive no new queue setting.
if [[ "$arm" == composed ]]; then
 queues="${KVSERVE_LC67_HW_QUEUES:-2}"
 [[ "$queues" =~ ^[1-9][0-9]*$ ]] || exit 2
 mounts+=(-e GPU_MAX_HW_QUEUES="$queues")
fi
if [[ "${KVOPT_VARIANT:-graph}" == graph ]];then
    mounts+=(-v "$PWD/model/qwen4_exp_decode_split.py:/usr/local/lib/python3.10/dist-packages/sglang/srt/models/qwen4_exp.py:ro")
fi
states=112
if [[ "$scene" == hbm && "$arm" == raw && -n "${KVSERVE_RAW_STATE_SLOTS:-}" ]]; then
    [[ "$KVSERVE_RAW_STATE_SLOTS" =~ ^[0-9]+$ ]]
    (( KVSERVE_RAW_STATE_SLOTS >= 16 && KVSERVE_RAW_STATE_SLOTS <= 112 ))
    states="$KVSERVE_RAW_STATE_SLOTS"
fi
# Exact budget is also checked against actual tensor storage and workspaces during binding.
if [[ "$scene" == hbm && "$arm" != raw ]]; then states=${KVSERVE_COMP_STATE_SLOTS:-64}; fi
tokens=$(python3 - "$states" "$scene" "$arm" <<'PY'
import sys,os
states=int(sys.argv[1])
budget=int(float(os.environ.get("KVSERVE_ACTIVE_GIB","6"))*2**30) if sys.argv[2]=="hbm" and sys.argv[3]!="raw" else 12<<30
state_bytes=28864512 # TP4: half the TP2 GDN/Conv heads; runtime bytes audited
# 12 FULL layers x 2 components x 1 head x 256 dims x BF16, plus 1/4-rate QSA.
per_token=12288+768
depth=int(os.environ.get('KVSERVE_SSD_DEPTH','2'))
allowance=(128 if sys.argv[2]=="hbm" else 320+64*(depth-2))<<20
# Charge the new QSA winner-index workspace inside the existing SSD budget.
if sys.argv[2]=='ssd' and sys.argv[3]=='composed' and os.environ.get('KVSERVE_QSA_SAFE_SCATTER')=='1':allowance+=8<<20
# The actual old SGLang Mamba pool includes its row-zero padding checkpoint.
print(((budget-(states+1)*state_bytes-allowance)//per_token//64-1)*64)
PY
)
# Size admission from the same active-pool formula for every arm; client concurrency is retained.
raw_context_tokens=$(( ${KVSERVE_PREFIX_TOKENS:-131072} + 500 + 16 + 64 ))
run_cap=$(( tokens / raw_context_tokens ))
(( run_cap >= 1 ))
(( run_cap <= concurrency )) || run_cap="$concurrency"
(( run_cap <= 12 )) || run_cap=12
if [[ -n "${KVSERVE_HBM_RUN_CAP:-}" ]]; then
 [[ "$scene" == hbm && "$KVSERVE_HBM_RUN_CAP" =~ ^[1-9][0-9]*$ ]]
 (( KVSERVE_HBM_RUN_CAP <= run_cap ))
 run_cap="$KVSERVE_HBM_RUN_CAP"
fi
printf '%s\n' "$run_cap" > "$tag.running-limit.txt"
graph_flags=(--disable-cuda-graph)
case "${KVOPT_VARIANT:-graph}" in
 baseline) ;;
 graph)
  graph_bs=();for b in 1 2 4 8 12;do if (( b <= run_cap ));then graph_bs+=("$b");fi;done
  if [[ "${graph_bs[-1]}" != "$run_cap" ]];then graph_bs+=("$run_cap");fi
  graph_flags=(--cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode "$run_cap" --cuda-graph-bs-decode "${graph_bs[@]}")
  if [[ "${KVSERVE_PREFILL_GRAPH:-0}" != 1 ]];then graph_flags+=(--disable-prefill-cuda-graph);fi
  ;;
 *) echo 'Unknown optimization variant' >&2;exit 2;;
esac
if [[ "$scene" != hbm || "$arm" != raw ]]; then
    flags+=(--enable-unified-cache-external-linker --unified-cache-external-linker-backend mooncake)
    mounts+=(-e KVSERVE_QWEN38_NAMESPACE=1
        -v "$code_dir/mamba_component.py:$pkg/unified_cache/components/mamba_component.py:ro"
        -v "$code_dir/unified_cache_linker.py:$pkg/unified_cache/unified_cache_linker.py:ro")
fi
if [[ "$scene" == ssd && ( "$arm" == int4 || "$arm" == composed || "$arm" == mixhq ) && "${KVSERVE_REQUEST_PREFETCH:-0}" == 1 ]]; then
    [[ "$schedule_policy" == fcfs ]] || { printf 'Request prefetch requires FCFS; choose it explicitly\n' >&2;exit 2; }
    flags+=(--mooncake-enable-waiting-queue-dfs-prefetch
        --mooncake-waiting-queue-dfs-prefetch-max-requests 16
        --mooncake-waiting-queue-dfs-prefetch-workers 2
        --mooncake-waiting-queue-dfs-prefetch-max-bytes "${KVSERVE_PREFETCH_BYTES:-2147483648}")
fi
[[ -z "$(ss -Hltn "sport = :$port")" ]]
/opt/hyhal/bin/hy-smi --showmemuse > "$tag.cards"
python3 - "$tag.cards" "${KVSERVE_PHYSICAL_CARDS:-0,1,2,3}" <<'CARDS'
import re,sys
cards={int(x) for x in sys.argv[2].split(',')};seen=set()
for line in open(sys.argv[1]):
 m=re.search(r'HCU\[(\d+)\].*HCU memory use.*?:\s*(\d+)',line)
 if m and int(m[1]) in cards:
  seen.add(int(m[1]));assert int(m[2])<=2,('Card occupied',line)
assert seen==cards,(seen,cards)
CARDS
if [[ "${KVSERVE_AUDIT_MODE:-0}" == 1 ]]; then
    mkdir -p "$PWD/audit-control-$tag"
    mounts+=(-v "$PWD/audit-control-$tag:/auditcontrol:ro"
        -e KVSERVE_AUDIT_FAULT_PATH=/auditcontrol/fail-next-read -e KVSERVE_AUDIT_FAIL_READ_NUMBER=3
        -e KVSERVE_AUDIT_VERIFY_KV=1)
fi
if [[ "$scene" == ssd && "${KVSERVE_CACHE_TIER:-}" != cpu ]]; then
    volume="zedong-q38-lcfull-$tag-$(date +%s)"
    docker volume create --label scnet.job=983290 --label scnet.role=qwen38-cpuoffload-1126 "$volume" > "$tag.volume"
    mounts+=(-v "$volume:/localssd" -e KVSERVE_LOCAL_SSD=/localssd/current)
    docker run --rm --pull=never -v "$volume:/localssd" --entrypoint bash "$image" -c 'mkdir /localssd/current'
    volume_path=$(docker volume inspect -f '{{.Mountpoint}}' "$volume")
    [[ "$volume_path" == /data/docker/volumes/zedong-q38-lcfull-* ]]
    findmnt -T /data/docker > "$tag.ssd-filesystem.txt"
    grep -q nvme "$tag.ssd-filesystem.txt"
    grep -q xfs "$tag.ssd-filesystem.txt"
fi
docker run --detach --init --pull=never --name "$name" --network host --shm-size=8g \
  --label scnet.job=983290 --label scnet.role=qwen38-cpuoffload-1126 \
  --memory=360g --memory-swap=360g --oom-score-adj=500 --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband --security-opt seccomp=unconfined \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro -v "$model:/model:ro" -v "$code_dir:/experiment:ro" \
  -v "$code_dir/scheduler.py:/usr/local/lib/python3.10/dist-packages/sglang/srt/managers/scheduler.py:ro" \
  -e ROCR_VISIBLE_DEVICES="${KVSERVE_PHYSICAL_CARDS:-0,1,2,3}" -e HIP_VISIBLE_DEVICES=0,1,2,3 -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e SGLANG_HOST_IP="$(hostname -I | awk '{print $1}')" -e NO_PROXY=127.0.0.1,localhost \
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  -e KVSERVE_CACHE_TIER="${KVSERVE_CACHE_TIER:-}" -e KVSERVE_CPU_CACHE_GIB="${KVSERVE_CPU_CACHE_GIB:-8}" \
  -e KVSERVE_DCU_NATIVE_DIR=/experiment/native -e KVSERVE_RESIDENT_CAP_BYTES="${KVSERVE_RESIDENT_CAP_BYTES:-999999999999}" \
  -v "$code_dir/breakable_cuda_graph_backend.py:/usr/local/lib/python3.10/dist-packages/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py:ro" -e KVSERVE_GRAPH_CAPTURE_SYNC=1 -e KVSERVE_PREFILL_GRAPH="${KVSERVE_PREFILL_GRAPH:-0}" \
  -v "$code_dir/hyperconnection_dynamic.py:/usr/local/lib/python3.10/dist-packages/sglang/srt/layers/hyperconnection.py:ro" -e KVSERVE_HC_DYNAMIC="${KVSERVE_HC_DYNAMIC:-2}" \
  -e KVSERVE_QSA_PRECOMPILE="${KVSERVE_QSA_PRECOMPILE:-1}" \
  -e KVSERVE_FAST_ENCODE_ROWS="${KVSERVE_FAST_ENCODE_ROWS:-1}" -e KVSERVE_BATCH_HEADERS=1 \
  -e KVSERVE_COMPOSED_CODEC="${KVSERVE_COMPOSED_CODEC:-bitpack4}" \
  -e KVSERVE_FUSED_COMPOSED="${KVSERVE_FUSED_COMPOSED:-1}" \
  -e KVSERVE_ENCODE_GROUPS="${KVSERVE_ENCODE_GROUPS:-8}" -e KVSERVE_RESTORE_TILE="${KVSERVE_RESTORE_TILE:-1024}" \
  -e KVSERVE_COMPACT_INDEX_MIN_TOKENS="${KVSERVE_COMPACT_INDEX_MIN_TOKENS:-32768}" \
  -e KVSERVE_COMPOSED_GRAPHS="${KVSERVE_COMPOSED_GRAPHS:-1}" -e KVSERVE_LAYERWISE="${KVSERVE_LAYERWISE:-1}" \
  -e KVSERVE_NATIVE_READERS="$KVSERVE_NATIVE_READERS" -e KVSERVE_NATIVE_KV_DEPTH="$KVSERVE_NATIVE_KV_DEPTH" -e KVSERVE_NATIVE_RECYCLE_ASYNC=0 \
  -e KVSERVE_SSD_DEPTH="${KVSERVE_SSD_DEPTH:-2}" -e KVSERVE_SSD_READERS="${KVSERVE_SSD_READERS:-2}" \
  -e KVSERVE_SSD_ENGINE="${KVSERVE_SSD_ENGINE:-auto}" \
  -e KVSERVE_PROFILE_LAYER_WAIT="${KVSERVE_PROFILE_LAYER_WAIT:-0}" -e KVSERVE_HBM_RUNTIME_CONFIG="${KVSERVE_HBM_RUNTIME_CONFIG:-0}" -e KVSERVE_ACTIVE_GIB="${KVSERVE_ACTIVE_GIB:-6}" -e KVSERVE_LC_FUSE_QSA="${KVSERVE_LC_FUSE_QSA:-0}" -e KVSERVE_LC_BATCH_COPY="${KVSERVE_LC_BATCH_COPY:-0}" -e KVSERVE_LC_COPY_TILE="${KVSERVE_LC_COPY_TILE:-4096}" -e KVSERVE_LC_DEFER_PUBLISH="${KVSERVE_LC_DEFER_PUBLISH:-0}" -e KVSERVE_LC_ENTRY_CHUNK="${KVSERVE_LC_ENTRY_CHUNK:-0}" -e KVSERVE_LC_VECTOR_DESCRIPTORS="${KVSERVE_LC_VECTOR_DESCRIPTORS:-0}" -e KVSERVE_LC_EARLY_STATE="${KVSERVE_LC_EARLY_STATE:-0}" -e KVSERVE_LC_HBM_LAYER_WINDOW="${KVSERVE_LC_HBM_LAYER_WINDOW:-4}" \
  -e KVSERVE_QSA_SAFE_SCATTER="${KVSERVE_QSA_SAFE_SCATTER:-0}" -e KVSERVE_DEFERRED_INDICES="${KVSERVE_DEFERRED_INDICES:-0}" \
  -e KVSERVE_GPU_INDICES="${KVSERVE_GPU_INDICES:-0}" -e KVSERVE_SSD_LAYERWISE="${KVSERVE_SSD_LAYERWISE:-0}" \
  -e KVSERVE_SSD_LAYER_WINDOW="${KVSERVE_SSD_LAYER_WINDOW:-16}" -e KVSERVE_SSD_KV_WIDTH="${KVSERVE_SSD_KV_WIDTH:-32}" \
  -e KVSERVE_SSD_PITCHED="${KVSERVE_SSD_PITCHED:-1}" -e KVSERVE_REQUEST_PREFETCH="${KVSERVE_REQUEST_PREFETCH:-0}" \
  -e KVSERVE_PREFETCH_BYTES="${KVSERVE_PREFETCH_BYTES:-2147483648}" -e KVSERVE_PREFETCH_KV_WIDTH="${KVSERVE_PREFETCH_KV_WIDTH:-128}" \
  -e KVSERVE_PREFETCH_MAX_REQUEST_BYTES="${KVSERVE_PREFETCH_MAX_REQUEST_BYTES:-50331648}" \
  -e KVSERVE_NUMA_TRANSPORT="${KVSERVE_NUMA_TRANSPORT:-off}" \
  -e KVSERVE_SSD_KV_GIB=48 -e KVSERVE_SSD_STATE_GIB=16 \
  -e KVSERVE_IO_CPUS="${KVSERVE_IO_CPUS:-}" -e KVSERVE_PROFILE_STAGES="${KVSERVE_PROFILE_STAGES:-0}" \
  -e KVSERVE_MC_MASTER_HOST=10.6.14.38 -e KVSERVE_MC_SEGMENTS=10.6.14.38:28152,10.6.14.38:28153,10.6.14.38:28154,10.6.14.38:28155 -e KVSERVE_MC_HOST="$(hostname -I | awk '{print $1}')" \
  -e MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=137438953472 -e MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=137438953472 \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=268435456 -e MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT=1 \
  -e MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1 -e MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES=134217728 -e MOONCAKE_OFFLOAD_USE_URING=1 \
  -e PYTHONPATH=/experiment -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4 \
  -e NCCL_SOCKET_IFNAME=eno1 -e NCCL_NET_PLUGIN=shca -e HSA_FORCE_FINE_GRAIN_PCIE=1 -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET --device /dev/shca-ioctl -e SGLANG_AUTO_NUMA_BIND=0 -e SGLANG_NUMA_BIND_V2=0 \
  -e SGLANG_USE_LIGHTOP=1 -e SGLANG_USE_FUSED_TOPK_SOFTMAX=1 -e SGLANG_USE_CAUSAL_CONV1D=1 \
  -e SGLANG_USE_AITER_LINEAR_ATTN=1 -e SGLANG_USE_AITER_AR=1 -e W8A8_SUPPORT_METHODS=3 \
  -e SGLANG_W4A8_TPMOE_BACKEND=aiter -e SGLANG_FORCE_AITER_MOE_C=1 -e SGLANG_ROCM_USE_AITER_MOE=0 \
  -e SGLANG_DP_USE_GATHERV=1 -e SGLANG_ENABLE_DP_GATHER_INT8=1 -e SGLANG_PLE_ETP_REDUCE_SCATTER=1 -e SGLANG_PLE_PIN_MEMORY=off \
  -e SGLANG_QSA_INDEXER_FP8_DECODE=0 -e KVOPT_VARIANT="${KVOPT_VARIANT:-graph}" "${mounts[@]}" \
  --entrypoint python3 "$image" -u -m sglang.launch_server --model-path /model --host 127.0.0.1 --port "$port" --trust-remote-code \
  --quantization slimquant_w4a8_marlin --tp-size 4 --ep-size 4 --nnodes 1 --node-rank "${KVSERVE_NODE_RANK:?}" --dist-init-addr 10.6.14.38:29578 --disable-custom-all-reduce --dp-size 1 --moe-runner-backend triton --dtype bfloat16 --attention-backend fa3 \
  --mem-fraction-static 0.94 --max-total-tokens "$tokens" --max-mamba-cache-size "$states" \
  --context-length "${KVSERVE_CONTEXT_LENGTH:-132096}" --chunked-prefill-size 8192 --max-prefill-tokens 8192 --max-running-requests "$run_cap" --random-seed 20261118 \
  --page-size 64 --kv-cache-dtype bfloat16 "${graph_flags[@]}" --skip-server-warmup --ple-offload-embedding \
  --enable-cache-report "${flags[@]}" > "$tag.container"
