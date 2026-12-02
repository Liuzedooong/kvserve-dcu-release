#!/usr/bin/env bash
set -euo pipefail
: "${ARM:?raw, int4, int8 or mixhq4}"
: "${RUN_TAG:?unique tag}"
storage_backend=${STORAGE_BACKEND:-mooncake_memory}
if [[ "$storage_backend" == mooncake_memory ]]; then
  : "${PROVIDER_RPC:?endpoint from owner_ready}"
  : "${PROVIDER_DATA_ENDPOINT:?transfer endpoint from owner_ready}"
elif [[ "$storage_backend" == local_ssd ]]; then
  [[ -z "${PROVIDER_RPC:-}" && -z "${PROVIDER_DATA_ENDPOINT:-}" ]] || {
    echo "Local SSD must not route data via Mooncake memory owner" >&2; exit 2; }
else
  echo "Unknown STORE backend" >&2; exit 2
fi
[[ "$ARM" == raw || "$ARM" == int4 || "$ARM" == int8 || "$ARM" == mixhq4 || "$ARM" == mixhq4plain ]]
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
work=$(cd "$(dirname "$0")/.." && pwd -P)
compat="$work/vllm_compat"
model=/public/share/rogon_admin/models/Qwen3-8B
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
name="codex-realstore-${ARM}-${RUN_TAG}-983290"
ssd_volume="kvserve-dcu-ssd-${RUN_TAG}"
ssd_mount="/localssd/${RUN_TAG}"
ssd_max=${SSD_MAX_BYTES:-51539607552}
ssd_args=()
if [[ "$storage_backend" == local_ssd ]]; then
  [[ "$RUN_TAG" =~ ^[a-z0-9-]+$ && "$ssd_max" =~ ^[0-9]+$ && "$ssd_max" -ge 2147483648 ]] || exit 2
  [[ $(docker info --format '{{.DockerRootDir}}') == /data/docker ]] || {
    echo "Docker persistent volumes are not on the node-local /data NVMe" >&2; exit 2; }
  [[ $(findmnt -T /data/docker -no SOURCE) == /dev/nvme* ]] || exit 2
  if docker volume inspect "$ssd_volume" >/dev/null 2>&1; then
    echo "SSD test volume already exists: $ssd_volume" >&2; exit 2
  fi
  docker volume create --name "$ssd_volume" >/dev/null
  volume_path=$(docker volume inspect "$ssd_volume" --format '{{.Mountpoint}}')
  [[ "$volume_path" == "/data/docker/volumes/$ssd_volume/_data" ]] || exit 2
  ssd_args=(-v "$ssd_volume:$ssd_mount:rw")
fi
port=${PORT:-18460}
active=${ACTIVE_KV_BYTES:-6442450944}
if [[ "$ARM" == raw || "$ARM" == int4 ]]; then
  proof=${PROOF_OBJECTS:-1}
else
  proof=${PROOF_OBJECTS:-0}
fi
batch=${BATCH_SIZE:-8}
get_batch=${GET_BATCH_SIZE:-$batch}
group_get=${GROUP_GET_BY_OWNER:-0}
trace_requests=${TRACE_REQUESTS:-1}
get_destination=${MOONCAKE_GET_DESTINATION:-}
adapter="$work/mooncake_adapter"
source_path=/work/mooncake_adapter
if [[ -n "${STORE_SOURCE_SNAPSHOT:-}" ]]; then
  [[ "$STORE_SOURCE_SNAPSHOT" =~ ^[a-z0-9-]+$ ]]
  adapter="$work/runner/$STORE_SOURCE_SNAPSHOT/mooncake_adapter"
  source_path="/work/runner/$STORE_SOURCE_SNAPSHOT/mooncake_adapter"
fi
if [[ "$ARM" != raw ]]; then
  encode_backend=${ENCODE_BACKEND:-fused}
else
  encode_backend=${ENCODE_BACKEND:-original}
fi
if [[ "$encode_backend" == fused ]]; then
  native=${NATIVE_SUBMIT:-$([[ "$ARM" == int4 ]] && echo 1 || echo 0)}
  restore=${RESTORE_BACKEND:-paged}
else
  native=${NATIVE_SUBMIT:-0}
  restore=${RESTORE_BACKEND:-original}
fi
[[ "$encode_backend" == original || "$encode_backend" == fused ]]
[[ "$ARM" != raw || "$encode_backend" == original ]]
[[ "$native" == 0 || "$native" == 1 ]]
[[ "$native" == 0 || ( "$ARM" == int4 && "$encode_backend" == fused ) ]]
[[ "$restore" == original || "$restore" == paged ]]
[[ "$ARM" != raw || "$restore" == original ]]
[[ "$group_get" == 0 || ( "$group_get" == 1 && "$restore" == paged ) ]]
[[ "$trace_requests" == 0 || "$trace_requests" == 1 ]]
if [[ -z "$get_destination" ]]; then
  get_destination=device
  if [[ "$ARM" != raw && "$restore" == paged && "$group_get" == 0 ]]; then
    get_destination=pinned_host
  fi
fi
[[ "$get_destination" == device || ( "$get_destination" == pinned_host && "$restore" == paged ) ]]
for file in "$adapter/store_adapter.py" "$work/mooncake_adapter/cpu_reference.py" \
  "$work/mooncake_adapter/mooncake_client.json" "$work/gpu_l2/gpu_l2_adapter.py" \
  "$work/gpu_l2/gather_scatter.py" "$work/gpu_l2/sitecustomize.py" "$work/kernel/int4_codec.py" \
  "$compat/worker.py" "$compat/adapter.py" "$work/mooncake_adapter/diagnostics.py" "$model/config.json"; do [[ -r "$file" ]]; done
if [[ "$encode_backend" == fused ]]; then
  [[ -r "$work/kernel/mooncake_fused_encode.py" ]]
fi
if [[ "$restore" == paged ]]; then
  [[ -r "$work/kernel/paged_int4_restore.py" ]]
fi
native_path=
if [[ "$native" == 1 ]]; then
  compgen -G "$work/mooncake_adapter/native_submit/scnet_native_submit.cpython-310-*.so" >/dev/null
  native_path=/work/mooncake_adapter/native_submit:
fi
trace_env=()
if [[ "${MOONCAKE_GET_TRACE:-0}" == 1 ]]; then
  [[ -r "$work/runner/libscnet_mooncake_get_trace.so" ]]
  [[ ! -e "$work/runner/$RUN_TAG-native-get.csv" ]]
  trace_env=(-e LD_PRELOAD=/work/runner/libscnet_mooncake_get_trace.so
             -e SCNET_MOONCAKE_TRACE=/work/runner/$RUN_TAG-native-get.csv)
fi
for namepart in events scheduler memory; do
  [[ ! -e "$work/mooncake_adapter/${RUN_TAG}-${ARM}-${namepart}.jsonl" ]] || { echo 'choose a fresh RUN_TAG' >&2; exit 2; }
done
if [[ "$ARM" == mixhq4 || "$ARM" == mixhq4plain ]]; then
  compgen -G "$work/native/kvserve_dcu_p0_hip_ops*.so" >/dev/null || {
    echo "Build the P0 Hadamard/MixHQ extension with vllm028/prepare.sh" >&2; exit 2; }
  [[ -r "$work/native/libkvserve_dcu_p1_bitpack4.so" ]] || {
    echo "P1 BitPack/Unpack backend is missing" >&2; exit 2; }
fi
docker image inspect "$image" >/dev/null
[[ "$(docker image inspect -f '{{.Id}}' "$image")" == "sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f" ]]
(cd "$compat" && sha256sum -c SHA256SUMS)
if docker inspect "$name" >/dev/null 2>&1; then echo 'container name exists' >&2; exit 2; fi
if ss -ltn "sport = :$port" | sed 1d | grep -q .; then echo 'port busy' >&2; exit 2; fi
if ! /usr/local/hyhal/bin/hy-smi | awk '$1 == 4 {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'; then
  echo 'physical HCU4 busy; refusing start' >&2; exit 2
fi
config=$(ARM="$ARM" RUN_TAG="$RUN_TAG" PROOF_OBJECTS="$proof" BATCH_SIZE="$batch" ENCODE_BACKEND="$encode_backend" NATIVE_SUBMIT="$native" \
  RESTORE_BACKEND="$restore" GET_BATCH_SIZE="$get_batch" GROUP_GET_BY_OWNER="$group_get" \
  MOONCAKE_GET_DESTINATION="$get_destination" TRACE_REQUESTS="$trace_requests" \
  PROVIDER_RPC="${PROVIDER_RPC:-}" PROVIDER_DATA_ENDPOINT="${PROVIDER_DATA_ENDPOINT:-}" STORAGE_BACKEND="$storage_backend" SSD_MAX_BYTES="$ssd_max" python3 - <<'PY'
import json, os
mode=os.environ['ARM']; tag=os.environ['RUN_TAG']
prefix={'raw':'raw-v1-', 'int4':'int4-g128-v1-', 'int8':'int8-g128-v1-', 'mixhq4':'hadamard-mixhq4-bitpack4-v1-', 'mixhq4plain':'mixhq4-bitpack4-v1-'}[mode]+tag
print(json.dumps({'kv_connector':'MooncakeStoreConnector','kv_role':'kv_both',
 'kv_load_failure_policy':'recompute','kv_connector_extra_config':{
 'cache_prefix':prefix,
 **({'preferred_segment':os.environ['PROVIDER_RPC']} if os.environ['STORAGE_BACKEND']=='mooncake_memory' else {}),
 'store_adapter_module_path':'store_adapter','lookup_async':False,'load_async':True,
 'kvserve_compression':{'format':mode,
   'storage_backend':os.environ['STORAGE_BACKEND'],
   'ssd_directory': '/localssd/'+tag if os.environ['STORAGE_BACKEND']=='local_ssd' else None,
   'ssd_max_bytes': int(os.environ['SSD_MAX_BYTES']), 'operator_profile':{'int4':'int4-g128','int8':'int8-g128','mixhq4':{'pipeline':['transformer','quantizer','codec'],'transformer':'hadamard','quantizer':'mixhq','codec':'bitpack4','group_size':1024,'quantizer_config':{'axis':'token','num_levels':15}},'mixhq4plain':'mixhq4-bitpack4','raw':'raw'}[mode],'batch_size':int(os.environ['BATCH_SIZE']),'proof_objects':int(os.environ['PROOF_OBJECTS']),
 'encode_backend':os.environ['ENCODE_BACKEND'],
 'restore_backend':os.environ['RESTORE_BACKEND'],'get_batch_size':int(os.environ['GET_BATCH_SIZE']),
 'group_get_by_owner':os.environ['GROUP_GET_BY_OWNER']=='1',
 'trace_requests':os.environ['TRACE_REQUESTS']=='1',
 'get_destination':os.environ['MOONCAKE_GET_DESTINATION'],
 'native_submit':os.environ['NATIVE_SUBMIT']=='1',
 'expected_provider_endpoint':os.environ['PROVIDER_DATA_ENDPOINT'] if os.environ['STORAGE_BACKEND']=='mooncake_memory' else None,
 'event_log':'/work/mooncake_adapter/'+tag+'-'+mode+'-events.jsonl'}}}))
PY
)
role=real-mooncake-store
if [[ "$storage_backend" == local_ssd ]]; then role=kvserve-local-nvme; fi
docker run -d --name "$name" --restart=no --network host --ipc host \
  "${trace_env[@]}" \
  --label scnet.job=983290 --label "scnet.role=$role" \
  --memory=90g --memory-swap=90g --cpus=16 --group-add video \
  "${ssd_args[@]}" \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$model:/models/qwen:ro" -v "$work:/work" \
  -v "$work/kvserve_v1:/src/kvserve_v1:ro" \
  -v "$work/native:/native:ro" \
  -v "$compat/worker.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:ro" \
  -v "$compat/adapter.py:/usr/local/lib/python3.10/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/adapter.py:ro" \
  -e ROCR_VISIBLE_DEVICES=4 -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH="/work:${native_path}$source_path:/work/mooncake_adapter:/work/gpu_l2:/work/kernel" \
  -e GPU_L2_SCHED_EVENTS="/work/mooncake_adapter/${RUN_TAG}-${ARM}-scheduler.jsonl" \
  -e GPU_L2_MEMORY_EVENTS="/work/mooncake_adapter/${RUN_TAG}-${ARM}-memory.jsonl" \
  -e MOONCAKE_CONFIG_PATH=/work/mooncake_adapter/mooncake_client.json -e KV_TRANSFER_CONFIG="$config" \
  -e TRITON_CACHE_DIR="/tmp/triton-realstore-${RUN_TAG}-${ARM}" --entrypoint /bin/bash "$image" -lc \
  "exec vllm serve /models/qwen --host 0.0.0.0 --port $port --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend uni --max-model-len 40960 --max-num-seqs ${MAX_NUM_SEQS:-4} --max-num-batched-tokens 32768 --gpu-memory-utilization 0.8 --kv-cache-memory-bytes=$active --enable-prefix-caching --enable-prompt-tokens-details --enforce-eager --trust-remote-code --kv-transfer-config \"\$KV_TRANSFER_CONFIG\""
