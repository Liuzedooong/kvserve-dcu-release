#!/bin/bash
set -euo pipefail
cd "${1:?}"
profile=${2:?}
role=prefill
card_pair=6,7
numa=(6 5)
pipeline="${QWEN_BENCH_PIPELINE:-on}"
chunked_prefill=8192
max_prefill=16384
mem_fraction=0.80
if [[ $profile == mixhq-qsa-pipeline || $profile == mixhq-qsa-local || $profile == fp8-qsa-raw || $profile == mixhq-qsa-frame48 ]]; then
  chunked_prefill=${QWEN_BENCH_CHUNK:-8192}
  max_prefill=${QWEN_BENCH_MAX_PREFILL:-16384}
  mem_fraction=${QWEN_BENCH_PREFILL_MEM_FRACTION:-0.80}
fi
port=40202
ip=12.6.14.38
case "$(hostname -s)" in
  f14r2n18) ;;
  f14r2n19) pipeline=off; role=decode; card_pair=0,1; numa=(0 3); port=40203; ip=12.6.14.39 ;;
  *) exit 2 ;;
esac
test -n "$(ip -o -4 addr show dev ib0 | awk -v target="$ip" '$4 ~ ("^" target "/")')"
test "$(cut -d: -f1 /sys/class/infiniband/shca_0/ports/1/state)" = 4
if [[ $profile == mixhq-qsa-local || $profile == mixhq-base-local ]]; then
  [[ $role = prefill ]] || exit 2
  port=39993
fi
test -z "$(ss -H -ltn "sport = :$port")"
if [[ $role = prefill && $port != 39993 ]]; then
  test -z "$(ss -H -ltn 'sport = :40204')"
fi
/opt/hyhal/bin/hy-smi --showmemuse > "$profile-$role.before"
awk -v cards="$card_pair" 'BEGIN {split(cards,a,",")} $0 ~ "HCU[[]" a[1] "[]]|HCU[[]" a[2] "[]]" && /HCU memory use/ {seen++; if ($NF != 0) busy=1} END {exit (busy || seen != 2)}' "$profile-$role.before"
model=/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp
image=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5
test -r "$model/config.json"
test -r "$model/model.safetensors.index.json"
docker image inspect "$image" --format '{{.Id}}'
name=zedong-qwen38-length-v2-$profile-$role
package=/usr/local/lib/python3.10/dist-packages/sglang/srt
extra=()
# Avoid a pinned PLE allocation stall during rank-zero startup.
ple=(-e SGLANG_PLE_PIN_MEMORY=off)
pd_args=(--disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
         --disaggregation-bootstrap-port 40204 --disaggregation-ib-device shca_0)
if [[ $port == 39993 ]]; then pd_args=(); fi
case "$profile" in
  mixhq-qsa-local|mixhq-base-local) ;;
  combined|fp8-direct|mixhq-direct|mixhq-lc-writeback|mixhq-current-6555|mixhq-qsa-pipeline|fp8-qsa-raw|mixhq-qsa-frame48)
    overlay=lc-overlay
    prefill_overlay=prefill.py
    if [[ $role == prefill && ${QWEN_4K_FLUSH_BEFORE_FORWARD:-0} == 1 ]]; then
      prefill_overlay=prefill_flush_before_forward.py
    fi
    conn=conn.py
    if [[ $profile == fp8-qsa-raw || $profile == mixhq-qsa-frame48 ]]; then conn=conn-next.py; fi
    extra=(
      -e PYTHONPATH=/capture/$overlay
      -e "QWEN_TUNE_DEFER_KV=${QWEN_TUNE_DEFER_KV:-0}"
      -e QWEN_PD_INT4_GDN=1 -e QWEN_PD_LC=1 -e "QWEN_PD_LC_TRACE=${QWEN_BENCH_TRACE:-1}" -e "QWEN_PD_LC_PIPELINE=$pipeline"
      -e KVSERVE_OLD_LC_META_PATH=/output/lc_opt_meta.json
      -v "$PWD/$overlay/base-conn.py:$package/disaggregation/base/conn.py:ro"
      -v "$PWD/$overlay/decode.py:$package/disaggregation/decode.py:ro"
      -v "$PWD/$overlay/$prefill_overlay:$package/disaggregation/prefill.py:ro"
      -v "$PWD/$overlay/utils.py:$package/disaggregation/utils.py:ro"
      -v "$PWD/$overlay/kv_cache_configurator.py:$package/mem_cache/kv_cache_configurator.py:ro"
      -v "$PWD/mooncake-package:$package/disaggregation/mooncake:ro"
    )
    if [[ $profile == fp8-qsa-raw ]]; then
      extra+=(-e "QWEN_PD_INT4_GDN=${QWEN_GDN_ONLY:-0}" -e QWEN_PD_LC=0 -e QWEN_PD_LC_PIPELINE=off -e QWEN_BENCH_FINAL_MARKS=1)
    elif [[ $profile = combined ]]; then
      extra+=(-v "$PWD/../lc-build:/output:ro"
              -v "$PWD/../lc-legacy-build:/lc-encoder:ro"
              -e QWEN_PD_LC_ENCODE_LIB=/lc-encoder/liblc.so)
    else
      extra+=(-v "$PWD/lc-build:/output:ro" -e QWEN_PD_SCHEDULE=direct)
      if [[ $profile = fp8-direct ]]; then
        extra+=(-e QWEN_PD_SPLIT=fp8 -e QWEN_PD_CALIBRATE=1)
      else
        extra+=(-e QWEN_PD_SPLIT=mixhq)
        if [[ $profile = mixhq-lc-writeback || $profile = mixhq-current-6555 || $profile = mixhq-qsa-pipeline || $profile = mixhq-qsa-frame48 ]]; then
          extra+=(-e QWEN_PD_LC_WRITEBACK=1)
          if [[ $profile = mixhq-current-6555 || $profile = mixhq-qsa-pipeline || $profile = mixhq-qsa-frame48 ]]; then
            extra+=(-e QWEN_PD_CURRENT_PATH=1)
          fi
        fi
      fi
    fi
    ;;
  *) exit 2 ;;
esac
if [[ $role == prefill && ( $profile == mixhq-qsa-pipeline || $profile == mixhq-qsa-local || $profile == fp8-qsa-raw || $profile == mixhq-qsa-frame48 ) ]]; then
  scatter=qsa_kv_pool.py
  if [[ ${QWEN_BENCH_SORTED_SCATTER:-0} == 1 ]]; then
    scatter=qsa_kv_pool_sorted.py
    extra+=(-e QWEN_QSA_SORTED_SCATTER=1)
  fi
  extra+=(-v "$PWD/lc-overlay/$scatter:$package/mem_cache/qsa_kv_pool.py:ro")
fi
if [[ $role == prefill && ${QWEN_TUNE_SPARSE_GQA:-0} == 1 ]]; then
  case "${QWEN_TUNE_QSA:-baseline}" in
    baseline)
      sparse=sparse_attn_gfx936.py
      ;;
    capture) sparse=sparse_attn_capture.py; extra+=(-v "$PWD/qsa-captures:/qsa-captures:rw") ;;
    candidate) sparse=sparse_attn_selected.py ;;
    qsa4k) sparse=sparse_attn_4k_selected.py ;;
    *) exit 2 ;;
  esac
  extra+=(-v "$PWD/qsa-tune/$sparse:$package/layers/attention/qsa/sparse_attn.py:ro")
fi
if [[ $role == prefill ]]; then
  extra+=(-v "$PWD/hc-kernels/parallel_state.py:$package/distributed/parallel_state.py:ro")
  case "${QWEN_TUNE_AR:-default}" in
    default) ;;
    aiter-large) extra+=(-e AITER_AR_MAX_SIZE_MB=512) ;;
    rccl-tree) extra+=(-e NCCL_ALGO=allreduce:tree) ;;
    *) exit 2 ;;
  esac
  moe_file=
  if [[ ${QWEN_MOE_FUSED_INT8:-0} == 1 ]]; then
    extra+=(-e QWEN_MOE_FUSED_INT8=1)
    moe_file=fused_moe_c.py
  fi
  if [[ ${QWEN_MOE_ROUTE_SORT:-0} == 1 ]]; then
    if [[ -n $moe_file ]]; then
      moe_file=fused_moe_c_combined.py
      if [[ ${QWEN_SPLIT_DECODE_GRAPH:-0} == 1 || ${QWEN_PREFILL_SILU_RUNTIME:-0} == 1 ]]; then
        moe_file=fused_moe_c_combined_silu.py
      fi

    else
      moe_file=fused_moe_c_route.py
    fi
  fi
  if [[ -n $moe_file ]]; then
    extra+=(-v "$PWD/moe-overlay/aiter/$moe_file:/usr/local/lib/python3.10/dist-packages/aiter/fused_moe_c.py:ro")
  fi
fi
if [[ $role == prefill && ${QWEN_PREFILL_MOE_TOP4:-0} == 1 ]]; then
  moe_overlay=slimquant_w4a8_marlin.py
  top4_mode=1
  if [[ ${QWEN_4K_WHOLE_BATCH_TOP4:-0} == 1 ]]; then
    moe_overlay=slimquant_4k_top4.py
    if [[ ${QWEN_4K_PREFILL_BUDGET:-32768} == 40960 ]]; then
      moe_overlay=slimquant_4k_top4_batch10.py
    fi
    top4_mode=4k-experiment
  fi
  if [[ -n ${QWEN_4K_MOE_TRIAL:-} ]]; then
    moe_overlay=slimquant_4k_shape_trials.py
    top4_mode="$QWEN_4K_MOE_TRIAL"
  fi
  extra+=(-e "QWEN_PREFILL_MOE_TOP4=$top4_mode" -v "$PWD/moe-overlay/$moe_overlay:$package/layers/quantization/slimquant_w4a8_marlin.py:ro")
fi
if [[ $role == decode && ${QWEN_AUDIT_DECODE_ROUTE:-0} == 1 ]]; then
  decode_moe=fused_moe_c_decode.py
  if [[ ${QWEN_DECODE_MOE_TUNED:-0} == 1 ]]; then
    decode_moe=fused_moe_c_wave.py
    extra+=(-e QWEN_DECODE_MOE_TUNED=1)
  fi
  extra+=(-v "$PWD/hc-kernels/$decode_moe:/usr/local/lib/python3.10/dist-packages/aiter/fused_moe_c.py:ro")
fi
if [[ $role == prefill && ${QWEN_PREFILL_SETTLE_TRIAL:-0} == 1 ]]; then
  extra+=(-v "$PWD/prefill-tune/prefill_delayer_ab.py:$package/managers/prefill_delayer.py:ro")
fi
if [[ $role == prefill && ${QWEN_AUDIT_QSA_ROPE:-0} == 1 ]]; then
  extra+=(-v "$PWD/qsa-index-audit/qsa_indexer.py:$package/layers/attention/qsa/qsa_indexer.py:ro")
fi
if [[ $role == prefill && ${QWEN_SCHEDULE_QSA_FAST:-0} == 1 ]]; then
  extra+=(-v "$PWD/qsa-4k/qsa_indexer.py:$package/layers/attention/qsa/qsa_indexer.py:ro")
fi
if [[ $role == decode && ${QWEN_TEST_DECODE_TOP4:-0} == 1 ]]; then
  extra+=(-e QWEN_DECODE_MOE_TOP4=1 -v "$PWD/moe-overlay/slimquant_decode_top4.py:$package/layers/quantization/slimquant_w4a8_marlin.py:ro")
fi
batch_args=()
if [[ $role == prefill && ${QWEN_4K_COALESCE:-0} == 1 ]]; then
  batch_args=(--enable-prefill-delayer --enable-prefill-idle-coalescing
              --prefill-idle-coalesce-max-delay-ms "${QWEN_4K_COALESCE_DELAY:-25}" --prefill-idle-coalesce-settle-ms "${QWEN_4K_COALESCE_SETTLE:-5}"
              --prefill-idle-coalesce-burst-max-delay-ms "${QWEN_4K_COALESCE_BURST:-50}"
              --prefill-idle-coalesce-max-batch-size "${QWEN_4K_COALESCE_BS:-8}")
fi
if [[ $role == prefill && ${QWEN_AUDIT_PREFILL_NORMAL:-0} == 1 ]]; then
  batch_args+=(--disable-overlap-schedule)
fi
if [[ $role == decode && ${QWEN_TEST_DECODE_NORMAL:-0} == 1 ]]; then
  batch_args+=(--disable-overlap-schedule)
fi
if [[ $role == decode && ${QWEN_DECODE_AR_RING_LL:-0} == 1 ]]; then
  batch_args+=(--custom-all-reduce-backend off)
  extra+=(-e NCCL_ALGO=Ring -e NCCL_PROTO=LL)
fi
graph_args=(--disable-cuda-graph)
if [[ $role == decode && ${QWEN_4K_DECODE_GRAPH:-0} == 1 ]]; then
  graph_args=(--disable-prefill-cuda-graph --cuda-graph-backend-decode breakable
              --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20)
fi
if [[ $role == prefill && ${QWEN_PREFILL_GRAPH_TRIAL:-0} == 1 ]]; then
  graph_args=(--disable-decode-cuda-graph --cuda-graph-backend-prefill breakable
              --cuda-graph-max-bs-prefill 32768 --cuda-graph-bs-prefill 16384 32768
              --max-total-tokens 131072)
  extra+=(-e SGLANG_BCG_PREFILL_MAX_CONTEXT=4096
          -v "$PWD/profiling/prefill_graph_runner.py:$package/model_executor/runner/prefill_cuda_graph_runner.py:ro")
fi
if [[ $role == decode ]]; then
  mem_fraction=${QWEN_BENCH_DECODE_MEM_FRACTION:-0.80}
  chunked_prefill=8192
  max_prefill=16384
fi
if [[ $profile == mixhq-qsa-frame48 ]]; then
  extra+=(-e "QWEN_BENCH_FRAME_MIB=${QWEN_BENCH_FRAME_MIB:-49}" -e QWEN_BENCH_FINAL_MARKS=1 -e QWEN_PD_LC_PIPELINE=ab -e QWEN_BENCH_QSA_DEDUP=ab -e QWEN_BENCH_EARLY_RESTORE=ab -e QWEN_BENCH_PACKED_SYMBOLS=ab -e QWEN_BENCH_AUX_OVERLAP=ab -e SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=1)
fi
if [[ $role == prefill ]]; then
  extra+=(-e QWEN_KV_COMM_TRACE=1)
  extra+=(-v "$PWD/profiling/gdn_backend.py:$package/layers/attention/linear/gdn_backend.py:ro"
          -v "$PWD/profiling/gdn_triton.py:$package/layers/attention/linear/kernels/gdn_triton.py:ro")

  for module in chunk_fwd chunk_delta_h gdn_kkt_filled gdn_kkt_grouped; do
    extra+=(-v "$PWD/gdn-overlay/$module.py:/usr/local/lib/python3.10/dist-packages/sglang/kernels/ops/attention/fla/$module.py:ro")
  done
  hc_source=hyperconnection
  if [[ $profile == mixhq-qsa-frame48 && -f "$PWD/hc-control/hc-ab-ready" ]]; then
    hc_source=hyperconnection_tunable
  fi
  extra+=(-v "$PWD/hc-kernels/$hc_source.py:$package/layers/hyperconnection.py:ro")
  for file in hc_packed hc_adjacent hc_recompute hc_folded; do
    extra+=(-v "$PWD/hc-kernels/$file.py:$package/layers/$file.py:ro")
  done
  if [[ ${QWEN_PREFILL_GRAPH_TRIAL:-0} == 1 ]]; then
    extra+=(-v "$PWD/profiling/qwen4_exp_prefill_graph.py:$package/models/qwen4_exp.py:ro")
  else
  extra+=(-v "$PWD/hc-kernels/qwen4_exp.py:$package/models/qwen4_exp.py:ro")
  fi
  extra+=(-v "$PWD/profiling/gdn_layout.py:$package/layers/qwen_prefill_gdn_layout.py:ro")

  light=/usr/local/lib/python3.10/dist-packages/lightop/quant
  extra+=(-v "$PWD/profiling/lightop_int8.py:$light/int8.py:ro"
          -v "$PWD/profiling/quant_runtime.py:$light/qwen_prefill_quant_runtime.py:ro")

fi
if [[ $role == decode && ${QWEN_SPLIT_DECODE_GRAPH:-0} == 1 ]]; then
  extra+=(-v "$PWD/profiling/qwen4_exp_decode_split.py:$package/models/qwen4_exp.py:ro")
fi
if [[ $role == decode ]]; then
  extra+=(-e QWEN_DECODE_BREAKDOWN=1 -e QWEN_DECODE_COALESCE_EXPERIMENT=1
          -v "$PWD/hc-kernels/tokenizer_manager_trace.py:$package/managers/tokenizer_manager.py:ro"
          -v "$PWD/hc-kernels/schedule_batch_trace.py:$package/managers/schedule_batch.py:ro")
fi
for arg in "${extra[@]}"; do
  case "$arg" in
    "$PWD/"*.py:*)
      bind_source=${arg%%:*}
      if [[ ! -f "$bind_source" ]]; then
        printf 'Missing active bind source %s\n' "$bind_source" >&2
        exit 1
      fi ;;
  esac
done
trap 'docker stop -t 8 "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
docker run --init --rm --pull=never --name "$name" --network host --ipc host   --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864   --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband   --security-opt seccomp=unconfined   -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro   -v "$model:/model:ro" -v "$PWD:/capture:ro" -v "$PWD/traces:/traces:rw"   -e "ROCR_VISIBLE_DEVICES=$card_pair" -e HIP_VISIBLE_DEVICES=0,1 -e CUDA_VISIBLE_DEVICES=0,1   -e "SGLANG_HOST_IP=$ip" -e "NO_PROXY=127.0.0.1,localhost,12.6.14.38,12.6.14.39"   -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=4   -e NCCL_SOCKET_IFNAME=ib0   -e SGLANG_USE_LIGHTOP=1 -e SGLANG_USE_FUSED_TOPK_SOFTMAX=1 -e SGLANG_USE_CAUSAL_CONV1D=1   -e SGLANG_USE_AITER_LINEAR_ATTN=1 -e SGLANG_USE_AITER_AR=1 -e W8A8_SUPPORT_METHODS=3   -e SGLANG_W4A8_TPMOE_BACKEND=aiter -e SGLANG_FORCE_AITER_MOE_C=1   -e SGLANG_ROCM_USE_AITER_MOE=0 -e SGLANG_DP_USE_GATHERV=1 -e SGLANG_ENABLE_DP_GATHER_INT8=1   -e SGLANG_PLE_ETP_REDUCE_SCATTER=1   "${ple[@]}" "${extra[@]}" --entrypoint python3 "$image" -u -m sglang.launch_server   --model-path /model --host "$ip" --port "$port" --trust-remote-code   --quantization slimquant_w4a8_marlin --tp-size 2 --dp-size 1 --ep-size 2   --moe-runner-backend triton --dtype bfloat16   --attention-backend fa3 --mem-fraction-static "$mem_fraction" --context-length 24576   --chunked-prefill-size "$chunked_prefill" --max-prefill-tokens "$max_prefill" --enable-request-time-stats-logging --max-running-requests "${QWEN_4K_MAX_RUNNING:-20}" --page-size 64   --kv-cache-dtype fp8_e5m2 "${graph_args[@]}" --disable-radix-cache   --skip-server-warmup --ple-offload-embedding --numa-node "${numa[@]}" "${pd_args[@]}" "${batch_args[@]}" > "$profile-$role.log" 2>&1 &
wait "$!"

