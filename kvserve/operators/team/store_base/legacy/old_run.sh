#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
  cat <<'HELP'
Usage:
  bash run.sh benchmark {store|l2|all} TAG [8|16] [--dry-run]
  bash run.sh arm {store-raw|store-int4|store-int8|store-mixhq4|store-mixhq4plain|l2-raw|l2-int4} TAG [8|16] [--dry-run]
  bash run.sh compare {store|l2|all} TAG [--int4-tag FULL_TAG] [--dry-run]

benchmark retains the existing BF16/INT4 comparison; arm store-int8 runs the new profile separately.
compare checks matching inputs and writes workload/TAG-SCENARIO-compared.json.
For a separately retried INT4 arm, pass its full tag with --int4-tag.
Benchmark requires the existing f14r2n18 job 983290 allocation, an idle HCU4,
the task-owned master container, and free ports; it stops only its own services.
TAG must be fresh and contain lowercase letters, digits or hyphens.
TRACE_REQUESTS=1 is required for Store per-request comparison.
For L2, set L2_NO_EVICT=0 to test safe LRU; default is no eviction.
HELP
}

if [[ $# == 0 || "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
action=$1
selection=${2:-}
tag=${3:-}
[[ "$tag" =~ ^[a-z0-9-]+$ ]] || { echo 'invalid or missing TAG' >&2; exit 2; }
case "$action" in
  benchmark)
    [[ "$selection" == store || "$selection" == l2 || "$selection" == all ]] || { usage >&2; exit 2; } ;;
  arm)
    [[ "$selection" == store-raw || "$selection" == store-int4 || "$selection" == store-int8 || "$selection" == store-mixhq4 || "$selection" == store-mixhq4plain || "$selection" == l2-raw || "$selection" == l2-int4 ]] || { usage >&2; exit 2; } ;;
  compare)
    [[ "$selection" == store || "$selection" == l2 || "$selection" == all ]] || { usage >&2; exit 2; } ;;
  *) usage >&2; exit 2 ;;
esac
shift 3
dry=0
if [[ "$action" == compare ]]; then
  out="$root/workload/$tag-$selection-compared.json"
  [[ ! -e "$out" ]] || { echo "comparison exists: $out" >&2; exit 2; }
  cmd=(python3 "$root/workload/compare_concurrent.py" --root "$root" --suite "$tag" --scenario "$selection" --out "$out")
  if [[ "${1:-}" == --int4-tag ]]; then
    [[ "$selection" != all && $# -ge 2 && "$2" =~ ^[a-z0-9-]+$ && "$2" == *-"$selection"-int4 ]] || {
      echo 'invalid INT4 tag; use the full tag ending in -store-int4 or -l2-int4' >&2; exit 2;
    }
    cmd+=("--$selection-int4-tag" "$2")
    shift 2
  fi
else
  concurrency=8
  if [[ "${1:-}" != --dry-run && $# -gt 0 ]]; then concurrency=$1; shift; fi
  [[ "$concurrency" == 8 || "$concurrency" == 16 ]] || { echo 'concurrency must be 8 or 16' >&2; exit 2; }
  cmd=(bash "$root/runner/run_concurrent.sh" "$tag" "$concurrency" "$selection")
fi
if [[ "${1:-}" == --dry-run ]]; then dry=1; shift; fi
[[ $# == 0 ]] || { usage >&2; exit 2; }
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
if [[ "$action" == compare ]]; then
  "${cmd[@]}" >/dev/null
  echo "Saved $out"
else
  exec "${cmd[@]}"
fi
