#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
# --tp 8 selects the matched 32K/C40/four-HCA preset through run.py.
exec python3 "$root/benchmarks/run.py" pd "$@"
