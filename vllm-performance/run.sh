#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
usage() {
  cat <<'HELP'
Usage:
  bash run.sh prepare /absolute/path/to/new-workdir
  bash run.sh benchmark /absolute/path/to/workdir {ssd_l3|hbm_cpu_offload|ssd|hbm|ssd-basic|hbm-basic} TAG [8|16] [--smoke] [--dry-run]
  bash run.sh benchmark /absolute/path/to/workdir pd TAG --prefill-host NODE --decode-host NODE [--dry-run]
  bash run.sh arm /absolute/path/to/workdir {ssd_l3|hbm_cpu_offload|ssd|hbm}-{raw|int4|mixhq4|mixhq4plain} TAG [8|16] [--smoke] [--dry-run]
  bash run.sh compare /absolute/path/to/workdir {ssd_l3|hbm_cpu_offload|ssd|hbm} TAG

Set KVSERVE_GPU to the physical HCU to use. Run directly on the compute node.
HELP
}
if [[ "${1:-}" == -h || "${1:-}" == --help || $# == 0 ]]; then usage; exit 0; fi
action=$1
workdir=${2:-}
[[ "$workdir" == /* ]] || { usage >&2; exit 2; }
shift 2
case "$action" in
  prepare)
    [[ $# == 0 ]] || { usage >&2; exit 2; }
    exec bash "$root/vllm028/prepare.sh" "$workdir"
    ;;
  benchmark|arm|compare)
    [[ -f "$workdir/prepare.ok" && -f "$workdir/store/run.sh" ]] || {
      echo "Prepare the work directory first: $workdir" >&2; exit 2; }
    if [[ "$action" == benchmark && "${1:-}" == pd ]]; then
      shift
      exec python3 -B "$root/vllm028/benchmark_pd.py" "$workdir" "$@"
    fi
    cd "$workdir"
    exec bash store/run.sh "$action" "$@"
    ;;
  *) usage >&2; exit 2 ;;
esac
