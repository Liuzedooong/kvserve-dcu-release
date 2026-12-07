#!/usr/bin/env bash
# Shared by the host launcher and the generated Store workspace.
export KVSERVE_VLLM_IMAGE=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
export KVSERVE_VLLM_IMAGE_ID=sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f
export KVSERVE_MODEL_DIR=${KVSERVE_MODEL_DIR:-/public/share/rogon_admin/models/Qwen3-8B}

check_image() {
  [[ "$(docker image inspect -f '{{.Id}}' "$KVSERVE_VLLM_IMAGE")" == "$KVSERVE_VLLM_IMAGE_ID" ]] || {
    echo "Required vLLM image is missing or has the wrong ID: $KVSERVE_VLLM_IMAGE ($KVSERVE_VLLM_IMAGE_ID)" >&2
    return 2
  }
}

check_gpu() {
  [[ "${KVSERVE_GPU:-}" =~ ^[0-9]+$ ]] || { echo 'Set KVSERVE_GPU to an idle physical HCU index' >&2; return 2; }
  /usr/local/hyhal/bin/hy-smi | awk -v gpu="$KVSERVE_GPU" '
    $1 ~ /^[0-9]+$/ && $1 == gpu {idle=($6 == "0%" && $7 == "0.0%")}
    END {exit !idle}
  ' || { echo "HCU $KVSERVE_GPU is busy or not visible" >&2; return 2; }
}

owns_docker_resource() {
  local kind=$1 name=$2
  local label='{{index .Config.Labels "org.kvserve.vllm-run"}}'
  [[ "$kind" != volume ]] || label='{{index .Labels "org.kvserve.vllm-run"}}'
  [[ "$(docker "$kind" inspect --format "$label" "$name" 2>/dev/null)" == "${KVSERVE_RUN_ID:?}" ]]
}
