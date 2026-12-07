#!/usr/bin/env bash
# Store pairs for local NVMe and a real Mooncake CPU memory tier.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
source "$root/env.sh"
suite=${1:?fresh lowercase suite tag}
concurrency=${2:-8}
selection=${3:-ssd}
turns=${REPLAY_TURNS:-5}
[[ "$turns" =~ ^[2-5]$ ]] || { echo "REPLAY_TURNS must be 2..5" >&2; exit 2; }
[[ "$suite" =~ ^[a-z0-9-]+$ && "$concurrency" =~ ^(8|16)$ ]]
scenario=${selection%%-*}
case "$scenario" in
  ssd|ssd_l3) backend=local_ssd ;;
  hbm_cpu_offload) backend=mooncake_memory ;;
  *) echo "Unsupported Store scenario $scenario" >&2; exit 2 ;;
esac
case "${selection#"$scenario"}" in
  '')
    arms=(raw mixhq4)
    [[ "$scenario" != ssd ]] || arms=(raw int4 mixhq4)
    ;;
  -basic) arms=(raw int4) ;;
  -raw|-int4|-int8|-mixhq4|-mixhq4plain) arms=("${selection#"$scenario"-}") ;;
  *) echo "Unsupported Store selection $selection" >&2; exit 2 ;;
esac
run="$root/runner/$suite"
[[ ! -e "$run" ]] || { echo "Choose a fresh suite $suite" >&2; exit 2; }
check_image
check_gpu
mkdir -- "$run"
KVSERVE_RUN_ID=$(python3 -c 'import uuid; print(uuid.uuid4().hex[:16])')
export KVSERVE_RUN_ID
master="kvserve-vllm-master-$KVSERVE_RUN_ID"
current=
current_volume=
owner=
cleanup() {
  rc=$?
  trap - EXIT
  if [[ -n "$current" ]] && owns_docker_resource container "$current"; then
    docker logs "$current" > "$run/$current.log" 2>&1 || true
    docker stop -t 15 "$current" >/dev/null 2>&1 || true
    docker rm "$current" >/dev/null 2>&1 || true
  fi
  if [[ -n "$current_volume" && "${SSD_KEEP_VOLUME:-0}" != 1 ]] && owns_docker_resource volume "$current_volume"; then
    docker volume rm "$current_volume" >/dev/null 2>&1 || true
  fi
  if [[ -n "$owner" ]] && owns_docker_resource container "$owner"; then
    docker rm -f "$owner" >/dev/null 2>&1 || true
  fi
  if owns_docker_resource container "$master"; then docker rm -f "$master" >/dev/null 2>&1 || true; fi
  echo "$rc" > "$run/exit"
  exit "$rc"
}
trap cleanup EXIT
mark(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/status.log"; }
for port in 18460 28551 28552 28553; do
  if ss -ltn "sport = :$port" | sed 1d | grep -q .; then
    echo "Required port busy: $port" >&2; exit 2
  fi
done
if [[ "$backend" == local_ssd && $(findmnt -T /data -no SOURCE) != /dev/nvme* ]]; then
  echo '/data is not the expected local NVMe SSD' >&2; exit 2
fi
bash "$root/runner/launch_master.sh" "$master" >/dev/null
for ((i=0;i<40;i++)); do
  ss -ltn 'sport = :28551' | sed 1d | grep -q . && break
  sleep .5
done
ss -ltn 'sport = :28551' | sed 1d | grep -q .

for arm in "${arms[@]}"; do
  if [[ "$backend" == mooncake_memory ]]; then
    # A new, same-capacity owner for each arm avoids leftover cache pressure.
    owner="kvserve-vllm-cpu-$KVSERVE_RUN_ID-$arm"
    budget_gib=$((concurrency * 5))
    owner_mem="$((budget_gib + 12))g"
    cpu_host=${KVSERVE_CPU_HOST:-$(hostname -I | awk '{print $1}')}
    docker run -d --pull=never --name "$owner" --network host --ipc host \
      --label "org.kvserve.vllm-run=$KVSERVE_RUN_ID" \
      --memory="$owner_mem" --memory-swap="$owner_mem" --cpus=4 \
      --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
      -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
      -v "$root:/work:ro" --entrypoint python3 "$KVSERVE_VLLM_IMAGE" \
      /work/mooncake_adapter/owner.py --master 127.0.0.1:28551 --local-host "$cpu_host" \
      --segment-bytes "$((budget_gib << 30))" >/dev/null
    ready=
    for ((i=0; i<90; i++)); do
      ready=$(docker logs "$owner" 2>&1 | grep '"event": "owner_ready"' | tail -1 || true)
      [[ -z "$ready" ]] || break
      sleep 1
    done
    [[ -n "$ready" ]] || { docker logs "$owner" >&2; exit 3; }
    printf '%s\n' "$ready" > "$run/$arm-owner.json"
    read -r provider_rpc provider_data < <(python3 -c 'import json, sys; s=json.load(sys.stdin); print(s["rpc_endpoint"], s["transfer_endpoint"])' <<< "$ready")
  fi
  tag="$suite-${scenario//_/-}-$arm"
  current="codex-realstore-$arm-$tag-$KVSERVE_RUN_ID"
  if [[ "$backend" == local_ssd ]]; then
    current_volume="kvserve-dcu-ssd-$tag-$KVSERVE_RUN_ID"
  fi
  mark "launching $scenario $arm"
  STORAGE_BACKEND="$backend" ARM="$arm" RUN_TAG="$tag" PROOF_OBJECTS=0 TRACE_REQUESTS=1 \
  PROVIDER_RPC="${provider_rpc:-}" PROVIDER_DATA_ENDPOINT="${provider_data:-}" \
  MAX_NUM_SEQS="$concurrency" ACTIVE_KV_BYTES=25769803776 \
    bash "$root/mooncake_adapter/launch.sh" </dev/null
  ready=0
  for ((i=0;i<160;i++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:18460/health >/dev/null 2>&1; then ready=1; break; fi
    [[ $(docker inspect -f '{{.State.Running}}' "$current") == true ]] || { echo "Store service crashed" >&2; exit 3; }
    sleep 3
  done
  [[ "$ready" == 1 ]] || { echo "Store service not ready" >&2; exit 3; }
  mark "replaying $scenario $arm"
  docker exec "$current" timeout 2400s python3 -u /work/workload/replay_concurrent.py \
    --trace /work/workload/c48-qwen3-8b-8x5/trace.jsonl \
    --out "/work/workload/run-$tag" --url http://127.0.0.1:18460/v1/completions \
    --concurrency "$concurrency" --turns "$turns" > "$run/$scenario-$arm-replay.log" 2>&1
  docker stop -t 15 "$current" >/dev/null
  docker logs "$current" > "$run/$current.log" 2>&1
  docker rm "$current" >/dev/null
  current=
  if [[ "$backend" == local_ssd ]]; then
    ARM="$arm" TAG="$tag" ROOT="$root" python3 - <<'PY'
import os,json
from pathlib import Path
root=Path(os.environ['ROOT'])
tag=os.environ['TAG'];arm=os.environ['ARM']
p=root/'mooncake_adapter'/f'{tag}-{arm}-events.jsonl'
events=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
ssd=[r for r in events if r.get('event')=='ssd_close']
if len(ssd)!=1 or not ssd[0].get('read_calls') or not ssd[0].get('physical_read_bytes'):
    raise RuntimeError('Real NVMe O_DIRECT read not confirmed; SSD scenario invalid')
if any(r.get('event')=='fatal_error' for r in events):
    raise RuntimeError('Store fatal error in SSD experiment')
print(json.dumps({'verified':'local NVMe O_DIRECT','arm':arm,'reads':ssd[0]['read_calls'],
                  'physical_read_bytes':ssd[0]['physical_read_bytes'],
                  'physical_write_bytes':ssd[0]['physical_write_bytes']}))
PY
    if [[ "${SSD_KEEP_VOLUME:-0}" != 1 ]]; then
      owns_docker_resource volume "$current_volume"
      docker volume rm "$current_volume" >/dev/null
    fi
    current_volume=
  else
    docker logs "$owner" > "$run/$arm-owner.log" 2>&1
    owns_docker_resource container "$owner"
    docker rm -f "$owner" >/dev/null
    owner=
  fi
  mark "completed $scenario $arm"
done
mark "all requested $scenario arms complete"
