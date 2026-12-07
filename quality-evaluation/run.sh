#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'bash run.sh {gpqa-diamond|aime|openmrcr} <DCU IDs> <absolute output directory> [--limit N]' \
        'bash run.sh {gpqa-diamond|aime|openmrcr} --check'
}

if [[ ${1:-} == --help || $# == 0 ]]; then usage; exit 0; fi
dataset=$1
shift
case "$dataset" in gpqa-diamond|aime|openmrcr) ;; *) usage >&2; exit 2 ;; esac

package=$(cd -- "$(dirname -- "$0")" && pwd -P)
share=/public/share/rogon_admin
cohorts=${EVAL_COHORTS:-"$share/kvsearch-fp8-e5m2-20261125/cohorts"}
prompts=${EVAL_PROMPTS:-"$share/kvsearch-qwen38-v2/data"}
model=${EVAL_MODEL:-"$share/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp"}
cohort="$cohorts/$dataset"
backend=${EVAL_BACKEND:-sglang}
case "$backend" in
    sglang)
        release="$package/configs/release.json"
        entry=/evaluation/src/evaluate.py
        marker='KVServe SGLang quality evaluation v1'
        ;;
    vllm)
        release="$package/vllm/release.json"
        entry=/evaluation/vllm/evaluate_vllm.py
        hcu_env=${EVAL_HCU_ENV:-"$share/kvsearch-qwen38-v2/tool/environment"}
        marker='KVServe vLLM quality evaluation v1'
        ;;
    *) printf 'Unknown evaluation backend: %s\n' "$backend" >&2; exit 2 ;;
esac
image_id=$(python3 -Bc 'import json, sys; print(json.load(open(sys.argv[1]))["image"])' "$release")

if [[ $# == 1 && $1 == --check ]]; then
    (cd "$package" && sha256sum --check --quiet SHA256SUMS)
    python3 -B "$package/src/quality_inputs.py" "$package/configs/$dataset.json" "$cohort/prepared.json" "$prompts" "$model"
    if [[ $backend == vllm ]]; then
        python3 -B "$package/vllm/check_runtime.py" "$hcu_env/runtime"
        test -d "$hcu_env/vendor"
    fi
    exit 0
fi

if (( $# < 2 )); then usage >&2; exit 2; fi
devices=$1
output=$2
shift 2
limit=0
while (( $# )); do
    case "$1" in
        --limit)
            if [[ ! ${2:-} =~ ^[1-9][0-9]{0,2}$ ]]; then usage >&2; exit 2; fi
            limit=$2
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ ! "$devices" =~ ^[0-7],[0-7],[0-7],[0-7]$ || "$output" != /* ]]; then usage >&2; exit 2; fi
test "$(tr ',' '\n' <<< "$devices" | sort -u | wc -l)" -eq 4
: "${SLURM_JOB_ID:?Run inside a Slurm allocation on its compute node.}"
: "${SLURM_JOB_NODELIST:?Missing Slurm node list.}"
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fx "$(hostname -s)" >/dev/null
"$BASH" "$package/run.sh" "$dataset" --check
test "$(docker image inspect -f '{{.Id}}' "$image_id")" = "$image_id"
/opt/hyhal/bin/hy-smi --showmemuse | awk -v list="$devices" '
    BEGIN { n = split(list, ids, ","); for (i = 1; i <= n; i++) wanted["HCU[" ids[i] "]"] = 1 }
    $1 in wanted { if ($NF !~ /^0+$/) busy = 1; if (!seen[$1]++) count++ }
    END { exit (busy || count != n) }
' || { printf 'Selected DCUs are occupied or unreadable: %s\n' "$devices" >&2; exit 2; }

umask 007
mkdir -p -- "$(dirname -- "$output")"
if mkdir -- "$output"; then
    chmod g+s "$output"
    printf '%s\n' "$marker" > "$output/.quality-evaluation"
else
    grep -Fx "$marker" "$output/.quality-evaluation" >/dev/null 2>&1 || {
        printf 'Use a new evaluation output directory for this backend.\n' >&2; exit 2;
    }
fi
output=$(cd -- "$output" && pwd -P)
run_id=$(printf '%s' "$output" | sha256sum | cut -c 1-16)
container="kvserve-eval-$backend-$dataset-$run_id"
printf 'Output %s\nContainer %s\n' "$output" "$container"
if [[ $backend == sglang ]]; then
    ipc=(--shm-size=8g)
    backend_args=(
        -e PYTHONPATH=/evaluation/src
        -e "ROCR_VISIBLE_DEVICES=$devices" -e HIP_VISIBLE_DEVICES=0,1,2,3 -e CUDA_VISIBLE_DEVICES=0,1,2,3
        -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e GPU_MAX_HW_QUEUES=2
        -e SGLANG_KV_LAYOUT_HCU_FA=1 -e SGLANG_USE_HND_KVCACHE=0 -e SGLANG_QSA_INDEXER_FP8_DECODE=0
        -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 -e SGLANG_AUTO_NUMA_BIND=0 -e SGLANG_NUMA_BIND_V2=0
        -e SGLANG_USE_LIGHTOP=1 -e SGLANG_USE_FUSED_TOPK_SOFTMAX=1 -e SGLANG_USE_CAUSAL_CONV1D=1
        -e SGLANG_USE_AITER_LINEAR_ATTN=1 -e SGLANG_USE_AITER_AR=1 -e W8A8_SUPPORT_METHODS=3
        -e SGLANG_W4A8_TPMOE_BACKEND=aiter -e SGLANG_FORCE_AITER_MOE_C=1 -e SGLANG_ROCM_USE_AITER_MOE=0
        -e SGLANG_DP_USE_GATHERV=1 -e SGLANG_ENABLE_DP_GATHER_INT8=1 -e SGLANG_PLE_ETP_REDUCE_SCATTER=1
        -e SGLANG_PLE_PIN_MEMORY=off
    )
else
    ipc=(--ipc host)
    backend_args=(
        -v "$hcu_env/runtime:/work/runtime:ro" -v "$hcu_env/vendor:/work/vendor:ro"
        -e "HIP_VISIBLE_DEVICES=$devices" -e PYTHONPATH=/evaluation/vllm:/evaluation/src:/work/runtime
        -e VLLM_HCU_PLE_PREFETCH_STREAM=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn
        -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
        -e XDG_CACHE_HOME=/var/cache/kvstudy -e TRITON_CACHE_DIR=/var/cache/kvstudy/triton
        -e TORCHINDUCTOR_CACHE_DIR=/var/cache/kvstudy/inductor -e VLLM_CACHE_ROOT=/var/cache/kvstudy/vllm
    )
fi

docker run -d --rm --init --pull=never --name "$container" --network host "${ipc[@]}" \
    --label "scnet.job=$SLURM_JOB_ID" --label scnet.role=kv-quality-evaluation \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri --group-add video \
    --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 --memory 460g --memory-swap 460g \
    --log-opt max-size=100m --log-opt max-file=3 \
    -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
    -v "$model:/model:ro" -v "$cohort/prepared.json:/cohort/prepared.json:ro" -v "$prompts:/data:ro" \
    -v "$package:/evaluation:ro" -v "$output:/work" -w /work \
    -e "EVAL_DATASET=$dataset" -e "EVAL_LIMIT=$limit" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
    "${backend_args[@]}" --entrypoint /bin/bash "$image_id" -o pipefail -c \
    'if [[ "$1" == vllm ]]; then unset ROCR_VISIBLE_DEVICES; fi; python3 -u "$2" 2>&1 | tee -a /work/run.log' \
    -- "$backend" "$entry"
