#!/usr/bin/env bash
# Scenario 2: one HBM budget, vLLM BF16 vs KVServe compressed HBM, LRU only.
set -euo pipefail
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
root=$(cd "$(dirname "$0")/.." && pwd -P)
suite=${1:?fresh suite tag}
concurrency=${2:-8}
selection=${3:-hbm}
turns=${REPLAY_TURNS:-5}
[[ "$suite" =~ ^[a-z0-9-]+$ && "$concurrency" =~ ^(8|16)$ && "$turns" =~ ^[2-5]$ ]]
case "$selection" in
 hbm) arms=(raw int4 mixhq4) ;;
 hbm-basic) arms=(raw int4) ;;
 hbm-raw|hbm-int4|hbm-int8|hbm-mixhq4|hbm-mixhq4plain) arms=("${selection#hbm-}") ;;
 *) echo "Invalid HBM selection $selection" >&2; exit 2 ;;
esac
run="$root/runner/$suite"
[[ ! -e "$run" ]] || { echo 'Suite name exists' >&2; exit 2; }
mkdir -p "$run"
master=codex-int4-mooncake-master-983290
current=
master_started=0
cleanup(){
  rc=$?
  trap - EXIT
  if [[ -n "$current" ]];then
    docker logs "$current" > "$run/$current.log" 2>&1 || true
    docker stop -t 15 "$current" >/dev/null 2>&1 || true
    docker rm "$current" >/dev/null 2>&1 || true
  fi
  if ((master_started));then docker stop -t 10 "$master" >/dev/null 2>&1 || true; fi
  printf '%s\n' "$rc" > "$run/exit"
  exit "$rc"
}
trap cleanup EXIT
mark(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/status.log"; }
[[ "$(docker inspect -f '{{.State.Status}} {{index .Config.Labels "scnet.role"}}' "$master")" == "exited int4-mooncake-master" ]]
for port in 18460 28551 28552 28553; do
  if ss -ltn "sport = :$port" | sed 1d | grep -q .; then exit 2; fi
done
docker start "$master" >/dev/null
master_started=1
for ((i=0;i<40;i++));do ss -ltn 'sport = :28551' | sed 1d | grep -q . && break;sleep .5;done
ss -ltn 'sport = :28551' | sed 1d | grep -q .
for arm in "${arms[@]}";do
  tag="$suite-hbm-$arm"
  mark "launching HBM $arm"
  if [[ "$arm" == raw ]];then
    current="kvserve-hbm-raw-$tag-983290"
    RUN_TAG="$tag" TOTAL_HBM_BYTES=25769803776 MAX_NUM_SEQS="$concurrency" \
      bash "$root/hbm_capacity/launch_raw.sh" </dev/null
  else
    current="kvserve-hbm-compressed-$tag-983290"
    case "$arm" in
      int4) profile=int4-g128 ;;
      int8) profile=int8-g128 ;;
      mixhq4) profile=hadamard-mixhq4-bitpack4 ;;
      mixhq4plain) profile=mixhq4-bitpack4 ;;
    esac
    RUN_TAG="$tag" KVSERVE_PROFILE="$profile" TOTAL_HBM_BYTES=25769803776 \
      ACTIVE_KV_BYTES=12884901888 MAX_NUM_SEQS="$concurrency" \
      bash "$root/hbm_capacity/launch_compressed.sh" </dev/null
  fi
  ready=0
  for ((i=0;i<160;i++));do
    if curl -fsS --max-time 3 http://127.0.0.1:18460/health >/dev/null 2>&1;then ready=1;break;fi
    [[ $(docker inspect -f '{{.State.Running}}' "$current") == true ]] || { echo 'HBM service stopped unexpectedly' >&2;exit 3; }
    sleep 3
  done
  [[ "$ready" == 1 ]] || { echo 'HBM service not ready' >&2;exit 3; }
  mark "replaying HBM $arm"
  docker exec "$current" timeout 2400s python3 -u /work/workload/replay_concurrent.py \
    --trace /work/workload/c48-qwen3-8b-8x5/trace.jsonl \
    --out "/work/workload/run-$tag" --url http://127.0.0.1:18460/v1/completions \
    --concurrency "$concurrency" --turns "$turns" > "$run/hbm-$arm-replay.log" 2>&1
  docker stop -t 15 "$current" >/dev/null
  docker logs "$current" > "$run/$current.log" 2>&1
  docker rm "$current" >/dev/null
  current=
  if [[ "$arm" != raw ]];then
    ARM="$arm" TAG="$tag" ROOT="$root" python3 - <<'PY'
import os,json
from pathlib import Path
root=Path(os.environ['ROOT'])
tag=os.environ['TAG']
p=root/'hbm_capacity'/f'{tag}-events.jsonl'
events=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
bound=[r for r in events if r.get('event')=='bound']
close=[r for r in events if r.get('event')=='close']
if len(bound)!=1 or len(close)!=1:
    raise RuntimeError('Missing compressed HBM budget evidence')
b=bound[0];c=close[0]
if not b.get('no_l2') or b.get('eviction_policy')!='LRU' or b.get('charged_bytes')>b.get('budget_bytes'):
    raise RuntimeError('HBM budget or LRU policy invalid')
if c.get('put_rejected'):
    raise RuntimeError('HBM cache violated LRU admission: unexpected rejected writes')
# In a pressure experiment, LRU evictions legitimately cause cache misses.
# They must be counted and translated into recomputation, not test failure.
print(json.dumps({'verified':'single-budget HBM','arm':os.environ['ARM'],
                  'charged_bytes':b['charged_bytes'],'budget_bytes':b['budget_bytes'],
                  'lru_evictions':c.get('evicted',0),'put_inserted':c.get('put_inserted',0),
                  'get_misses':c.get('get_misses',0)}))
PY
  fi
  mark "completed HBM $arm"
done
mark 'all requested HBM arms complete'
