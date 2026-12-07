#!/usr/bin/env bash
# Store benchmarks for SSD L3, HBM + CPU and standalone HBM.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
usage(){
cat <<'HELP'
Usage:
  bash store/run.sh benchmark {ssd_l3|hbm_cpu_offload|ssd|hbm|all|ssd-basic|hbm-basic} TAG [8|16] [--smoke] [--dry-run]
  bash store/run.sh arm {ssd_l3|hbm_cpu_offload|ssd|hbm}-{raw|int4|int8|mixhq4|mixhq4plain} TAG [8|16] [--smoke] [--dry-run]
  bash store/run.sh compare {ssd_l3|hbm_cpu_offload|ssd|hbm|all} TAG [--dry-run]

ssd_l3: MooncakeStoreConnector on same-node NVMe O_DIRECT payload objects.
hbm_cpu_offload: fixed GPU KV budget plus a real Mooncake CPU cache tier.
hbm: one 24GiB physical HBM KV budget; LRU for both BF16 and compressed KV,
     no GPU L2, no full-pool reject-on-write policy.
The aligned Store presets pair BF16 and MixHQ4. The legacy hbm preset
retains standalone HBM capacity tests. -basic pairs BF16 and INT4.
Default 8 warmup+32 measured (8 concurrency) or 16+64 (16 concurrency).
--smoke runs only 1 measurement wave after warmup; NOT a performance study.
Select a fresh lowercase TAG each run. Test containers and Docker SSD volumes
are owned and cleaned by their runner, without altering other Slurm processes.
The owner-backed HBM + CPU preset uses the same HBM and host budgets in both arms.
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
  benchmark:ssd_l3|benchmark:hbm_cpu_offload|benchmark:ssd|benchmark:hbm|benchmark:all|benchmark:ssd-basic|benchmark:hbm-basic) ;;
  arm:ssd_l3-*|arm:hbm_cpu_offload-*|arm:ssd-*|arm:hbm-*)
    [[ "${scenario#*-}" =~ ^(raw|int4|int8|mixhq4|mixhq4plain)$ ]] || { usage >&2; exit 2; }
    ;;
  compare:ssd_l3|compare:hbm_cpu_offload|compare:ssd|compare:hbm|compare:all) ;;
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
    run env REPLAY_TURNS="$turns" bash "$root/runner/run_store.sh" "$tag-ssd" "$concurrency" ssd
    run env REPLAY_TURNS="$turns" bash "$root/runner/run_hbm.sh" "$tag-hbm" "$concurrency" hbm
  else
    study=${scenario%%-*}
    runner=run_store.sh
    [[ "$study" != hbm ]] || runner=run_hbm.sh
    run env REPLAY_TURNS="$turns" bash "$root/runner/$runner" "$tag" "$concurrency" "$scenario"
  fi
fi
