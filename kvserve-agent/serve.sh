#!/usr/bin/env bash
set -euo pipefail
ROLE_PORT=${1:?port}
HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
export KVS_CTRL_FILE=${2:?control}
MODEL=${3:?model}
ROOT=$(cd "$(dirname "$0")" && pwd)
TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/kvs.XXXXXXXX")
export TMPDIR
if [[ -n "${STEP5_PLUGIN:-}" ]]; then
    cp -r "$STEP5_PLUGIN/vllm_hcu" "$TMPDIR/"
    site=$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
    for so in "$site"/vllm_hcu/hcu_ops*.so; do
        [[ -f "$so" ]] && ln -sf "$so" "$TMPDIR/vllm_hcu/"
    done
fi
export PYTHONPATH="$ROOT/hook:$TMPDIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_MODELSCOPE=0 VLLM_SERVER_DEV_MODE=1
export VLLM_KV_CACHE_LAYOUT=NHD VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_PD_SPLIT=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export VLLM_HCU_USE_CUSTOM_OPS=1 VLLM_HCU_USE_FLASH_ATTN=1 VLLM_HCU_USE_FLASH_ATTN_UNIFIED=1
export VLLM_ROCM_USE_AITER_MOE=1 VLLM_USE_FLASH_ATTN_FP8=1 VLLM_HCU_USE_LIGHTOP_MOE_ALIGN=1
export VLLM_STEP5_MIXED_DENSE_INT8=1 VLLM_HCU_STEP5_FP8_DENSE=0 VLLM_HCU_STEP5_INT8_DENSE=0
export VLLM_HCU_STEP5_FP8_BF16_MOE=0 VLLM_HCU_STEP5_FUSED_GATE=1 VLLM_HCU_TRITON_TOKEN_FP8_QUANT=1
export VLLM_HCU_STEP5_QKV_INDEXER=1 VLLM_HCU_PIN_MEMORY=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=0
export VLLM_STEP5_PCP=0 VLLM_STEP5_NATIVE_W4A8=0 VLLM_PP_LAYER_PARTITION="46,46"
export VLLM_HCU_STEP5_SWA_FUSED_QK=0 VLLM_HCU_STEP5_LAZY_FP8_ATTN=0
export VLLM_HCU_EP_FUSED_MOE=0 VLLM_HCU_EP_FUSED_COMBINE=0 VLLM_HCU_DP_CUSTOM_AG=0
export VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM=1 VLLM_HCU_USE_FUSE_MOE_GATE=1 VLLM_HCU_USE_LIGHTOP_EP_SCATTER=1
export VLLM_HCU_USE_CUSTOM_SILU_AND_MUL=1 VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM=1
export AITER_PTQ_I8_BACKEND=triton HCU_DBO_MIN_TOKENS=65536
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_MAX_NCHANNELS=8 HCU_EP_DIRECT_SUM=16384 HCU_SHARED_EXPERTS_STREAM_MIN_TOKENS=4096
export HSA_FORCE_FINE_GRAIN_PCIE=1 HIP_FORCE_DEV_KERNARG=1 GPU_MAX_HW_QUEUES=4 OMP_NUM_THREADS=1
export VLLM_HOST_IP="$HOST_IP"
export TRITON_CACHE_DIR=$TMPDIR/triton XDG_CACHE_HOME=$TMPDIR/cache
export MASTER_ADDR="$HOST_IP" MASTER_PORT=$((ROLE_PORT + 50))
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset ROCBLAS_TENSILE_LIBPATH HIPBLASLT_TUNING_OVERRIDE_FILE
export NO_PROXY="127.0.0.1,localhost,$HOST_IP" no_proxy="127.0.0.1,localhost,$HOST_IP"

extra=()
if [[ ${KVS_TRUST_CODE:-0} == 1 ]]; then extra+=(--trust-remote-code); fi
exec vllm serve "$MODEL" --tokenizer "$MODEL" --served-model-name step5 \
  --api-server-count 1 --host 127.0.0.1 --port "$ROLE_PORT" \
  --distributed-executor-backend mp \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --enable-expert-parallel --enable-ep-weight-filter \
  --all2all-backend allgather_reducescatter --moe-backend auto \
  --enable-prefix-caching --language-model-only --enforce-eager \
  --limit-mm-per-prompt '{"image":0}' --kv-cache-dtype fp8_e4m3 \
  --max-model-len 32768 --max-num-batched-tokens 8192 --max-num-seqs 2 \
  --gpu-memory-utilization "${STEP5_MEMORY_UTILIZATION:-0.90}" "${extra[@]}"
