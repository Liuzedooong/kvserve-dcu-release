#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
action=${1:-selftest}
shift || true
require_vars() {
    local name
    for name in "$@"; do
        if [[ -z ${!name:-} ]]; then
            printf 'BLOCKED: set %s (see README.md)\n' "$name" >&2
            exit 2
        fi
    done
}
case "$action" in
 selftest) exec python3 -B "$root/test_step5.py" "$@" ;;
 verify) require_vars STEP5_OUT; exec python3 -B "$root/verify.py" "$STEP5_OUT" ;;
 --help|-h|help) exec python3 -B "$root/runner.py" --help ;;
 all|check|smoke|run)
    require_vars STEP5_MODEL STEP5_REVISION STEP5_DATA STEP5_OUT
    if [[ "$action" == all ]]; then
        python3 -B "$root/test_step5.py"
    fi
    exec python3 -B "$root/runner.py" "$action" --model "$STEP5_MODEL" --model-id "$STEP5_REVISION" \
      --data "$STEP5_DATA" --out "$STEP5_OUT" "$@" ;;
 *) echo 'Usage: bash run.sh {all|selftest|check|smoke|run|verify} [--dataset hotpotqa|humaneval|openmrcr]' >&2; exit 2 ;;
esac
