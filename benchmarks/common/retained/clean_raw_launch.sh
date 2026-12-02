#!/bin/bash
set -euo pipefail
cd "${1:?workdir}"
mode=${2:-compat}
[[ $mode != fp8-qsa-raw ]] || mode=compat
[[ $mode == vendor || $mode == compat ]] || exit 2
role=${KVSERVE_PD_ROLE:?}
tp=${KVSERVE_PD_TP:-2}
ib=${KVSERVE_PD_IB:-shca_0}
visible=$(seq -s, 0 "$((tp-1))")
c=${KVSERVE_PD_CONCURRENCY:-20}
graph_bs=()
for b in 1 2 4 8 12 16 20 32 48 64; do
 (( b > c )) || graph_bs+=("$b")
done
[[ ${graph_bs[-1]} == "$c" ]] || graph_bs+=("$c")
if [[ $role == prefill ]];then cards=${KVSERVE_PHYSICAL_CARDS:?};ip=${KVSERVE_PD_PREFILL_IP:?};port=${KVSERVE_PORT:?};mem=0.73;cache=(--mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size "${KVSERVE_PD_MAMBA_SLOTS:-120}")
elif [[ $role == decode ]];then cards=${KVSERVE_PD_DECODE_CARDS:?};ip=${KVSERVE_PD_DECODE_IP:?};port=$((KVSERVE_PORT+1));mem=0.80;cache=(--disable-radix-cache)
else exit 2;fi
read -ra numa <<< "${KVSERVE_PD_NUMA//,/ }"
image=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5
name="kvserve-unified-${KVSERVE_RUN_TAG:?}-$role"
graph=(--disable-prefill-cuda-graph)
if [[ ${KVOPT_VARIANT:-graph} == graph ]];then graph+=(--cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode "$c" --cuda-graph-bs-decode "${graph_bs[@]}")
else graph+=(--disable-decode-cuda-graph);fi
extra=()
if [[ $mode == compat ]];then
 # Factory W4A8 backend selector: default LightOP weight repack OOMs before KV allocation on TP2.
 # This loads the image's unmodified AITER backend; no MoE-C force/tuning option or code overlay.
 extra+=(-v "$PWD/raw-compat:/raw-compat:ro" -e PYTHONPATH=/raw-compat -e SGLANG_W4A8_TPMOE_BACKEND=aiter)
 for rel in disaggregation/base/conn.py disaggregation/utils.py disaggregation/prefill.py disaggregation/decode.py disaggregation/mooncake/conn.py mem_cache/kv_cache_configurator.py;do
  extra+=(-v "$PWD/raw-compat/srt/$rel:/usr/local/lib/python3.10/dist-packages/sglang/srt/$rel:ro")
 done
fi
cmd=(docker run --init --rm --pull=never --name "$name" --label scnet.role=kvserve-unified-20261126 --label "kvserve.run=${KVSERVE_RUN_TAG}" --network host --ipc host
 --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864
 --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband
 --security-opt seccomp=unconfined -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro -v "${KVSERVE_MODEL_PATH:?}:/model:ro"
 -e "ROCR_VISIBLE_DEVICES=$cards" -e "HIP_VISIBLE_DEVICES=$visible" -e "CUDA_VISIBLE_DEVICES=$visible"
 -e "SGLANG_HOST_IP=$ip" -e NCCL_SOCKET_IFNAME=ib0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=4 -e PYTHONUNBUFFERED=1
 "${extra[@]}" --entrypoint python3 "$image" -u -m sglang.launch_server
 --model-path /model --host "$ip" --port "$port" --trust-remote-code --quantization slimquant_w4a8_marlin
 --tp-size "$tp" --dp-size 1 --ep-size "$tp" --dtype bfloat16 --attention-backend fa3 --kv-cache-dtype fp8_e5m2
 --context-length "${KVSERVE_PD_CONTEXT_LENGTH:?}" --mem-fraction-static "$mem" --chunked-prefill-size 32768 --max-prefill-tokens 32768 --max-running-requests "$c" --page-size 64
 --enable-request-time-stats-logging --decode-log-interval 1 --skip-server-warmup --ple-offload-embedding --numa-node "${numa[@]}"
 --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake --disaggregation-bootstrap-port "${KVSERVE_PD_BOOTSTRAP_PORT:?}" --disaggregation-ib-device "$ib"
 "${graph[@]}" "${cache[@]}")
if [[ ${KVSERVE_PLAN_ONLY:-0} == 1 ]];then python3 -c 'import json,sys;print(json.dumps(sys.argv[1:]))' "${cmd[@]}";exit;fi
/opt/hyhal/bin/hy-smi --showmemuse > "raw-$role.before"
awk -v cards="$cards" 'BEGIN {n=split(cards,a,","); for(i=1;i<=n;i++) selected["HCU[" a[i] "]"]=1} $1 in selected && /HCU memory use/ {seen++; if ($NF != 0) busy=1} END {exit (busy || seen != n)}' "raw-$role.before"
test -z "$(docker ps -a --filter name="^/$name$" --format '{{.Names}}')"
trap 'docker stop -t 8 "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"${cmd[@]}" > "fp8-qsa-raw-$role.log" 2>&1 & wait "$!"
