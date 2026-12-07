#!/usr/bin/env bash
set -euo pipefail

export EVAL_BACKEND=vllm
exec bash "$(dirname -- "$0")/../run.sh" "$@"
