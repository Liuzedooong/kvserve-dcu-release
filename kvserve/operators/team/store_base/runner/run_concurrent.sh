#!/usr/bin/env bash
set -euo pipefail
echo 'Legacy Store+GPU L2 runner is retired from active experiments.' >&2
echo 'Use store/run.sh benchmark {ssd|hbm|all}, not run_concurrent.sh.' >&2
exit 2
