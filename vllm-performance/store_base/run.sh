#!/usr/bin/env bash
# The only supported current experiment matrix: local SSD or single-budget HBM.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
usage(){
cat <<'HELP'
Usage:
  bash store/run.sh benchmark {ssd|hbm|all|ssd-basic|hbm-basic} TAG [8|16] [--smoke] [--dry-run]
  bash store/run.sh arm {ssd-raw|ssd-int4|ssd-int8|ssd-mixhq4|ssd-mixhq4plain|hbm-raw|hbm-int4|hbm-int8|hbm-mixhq4|hbm-mixhq4plain} TAG [8|16] [--smoke] [--dry-run]
  bash store/run.sh compare {ssd|hbm|all} TAG [--dry-run]

ssd: MooncakeStoreConnector + KVServe on same-node NVMe O_DIRECT payload objects.
hbm: one 24GiB physical HBM KV budget; LRU for both BF16 and compressed KV,
     no GPU L2, no full-pool reject-on-write policy.
-basic compares BF16 and INT4 only; full ssd/hbm additionally tests MixHQ4.
Default 8 warmup+32 measured (8 concurrency) or 16+64 (16 concurrency).
--smoke runs only 1 measurement wave after warmup; NOT a performance study.
Select a fresh lowercase TAG each run. Test containers and Docker SSD volumes
are owned and cleaned by their runner, without altering other Slurm processes.
Legacy 2026-11-17 host-memory Store and GPU L2 scripts are not used here.
HELP
}
if [[ $# == 0 || "${1:-}" == -h || "${1:-}" == --help ]];then usage;exit 0;fi
if [[ $# -lt 3 ]];then usage >&2;exit 2;fi
command=$1;scenario=${2:-};tag=${3:-}
[[ "$tag" =~ ^[a-z0-9-]+$ ]] || { echo 'TAG must be lowercase alphanumeric/hyphens' >&2;exit 2; }
shift 3
concurrency=8
if [[ "$command" != compare && "${1:-}" =~ ^(8|16)$ ]];then concurrency=$1;shift;fi
smoke=0;dry=0
for option in "$@";do
  case "$option" in
    --smoke) [[ "$command" != compare ]] || exit 2;smoke=1 ;;
    --dry-run) dry=1 ;;
    *) usage >&2;exit 2 ;;
  esac
done
case "$command:$scenario" in
  benchmark:ssd|benchmark:hbm|benchmark:all|benchmark:ssd-basic|benchmark:hbm-basic) ;;
  arm:ssd-raw|arm:ssd-int4|arm:ssd-int8|arm:ssd-mixhq4|arm:ssd-mixhq4plain|\
  arm:hbm-raw|arm:hbm-int4|arm:hbm-int8|arm:hbm-mixhq4|arm:hbm-mixhq4plain) ;;
  compare:ssd|compare:hbm|compare:all) ;;
  *) usage >&2;exit 2 ;;
esac
run(){
  if ((dry));then printf '%q ' "$@";printf '\n';else "$@";fi
}
if [[ "$command" == compare ]];then
  if [[ "$scenario" == all ]];then
    for one in ssd hbm;do
      run python3 "$root/workload/compare_scenarios.py" --root "$root" --scenario "$one" \
        --suite "$tag-$one" --out "$root/workload/$tag-$one-compared.json"
    done
  else
    run python3 "$root/workload/compare_scenarios.py" --root "$root" --scenario "$scenario" \
      --suite "$tag" --out "$root/workload/$tag-$scenario-compared.json"
  fi
else
  turns=$((smoke ? 2 : 5))
  if [[ "$scenario" == all ]];then
    for one in ssd hbm;do
      run env REPLAY_TURNS="$turns" bash "$root/runner/run_$one.sh" "$tag-$one" "$concurrency" "$one"
    done
  else
    study=${scenario%%-*}
    run env REPLAY_TURNS="$turns" bash "$root/runner/run_$study.sh" "$tag" "$concurrency" "$scenario"
  fi
fi
