#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 5 ]]; then
    printf 'Usage: %s JOB_ID NODE IDLE_CARD PD_PLAN_DIR FIXTURE [verify_fp8_codec.py options]\n' "$0" >&2
    exit 2
fi
job=$1; node=$2; card=$3; runtime=$(realpath "$4"); fixture=$(realpath "$5")
shift 5
root=$(cd "$(dirname "$0")/../.." && pwd)
image=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["image"])' "$root/MANIFEST.json")
test -f "$fixture" && test -f "$runtime/d256/libqwen-pair.so"
timeout 15s srun --jobid="$job" --overlap --exact --input=none -N1 -n1 -c1 -w "$node" \
    /opt/hyhal/bin/hy-smi -d "$card" --showuse --showmemuse | awk '
    /HCU memory use/ {m++; if ($NF>2) busy=1}
    /HCU use/ {u++; if ($NF>0) busy=1}
    END {exit m!=1 || u!=1 || busy}'
srun --jobid="$job" --overlap --exact --input=none --cpu-bind=none -N1 -n1 -c6 -w "$node" \
    docker run --rm --pull=never --network none --ipc private --group-add video --ulimit memlock=-1:-1 --cap-add IPC_LOCK \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
    -v "$runtime:/capture:ro" -v "$runtime/lc-build:/output:ro" -v "$fixture:/fixture.pt:ro" -v "$root:/release:ro" \
    -e ROCR_VISIBLE_DEVICES="$card" -e HIP_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 \
    -e GPU_MAX_HW_QUEUES=2 -e OMP_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 \
    --name "kvserve-fp8-check-$job-$$" --entrypoint python3 "$image" \
    -B /release/benchmarks/pd/verify_fp8_codec.py --fixture /fixture.pt "$@"
