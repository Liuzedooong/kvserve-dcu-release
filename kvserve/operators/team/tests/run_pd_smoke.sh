#!/usr/bin/env bash
# Run from the SCNet login node. Does not affect unrelated Slurm steps.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
PROFILE=${1:-int8}
TAG=${2:-kvserve-${PROFILE}-smoke-$(date +%s)}
[[ "$PROFILE" == int8 || "$PROFILE" == int4 || "$PROFILE" == raw || "$PROFILE" == mixhq4 || "$PROFILE" == mixhq4plain ]]
[[ "$TAG" =~ ^[a-z0-9-]+$ ]]
[[ -f "$ROOT/run/mooncake_connector.py" ]]
mkdir -p "$ROOT/run/$TAG"
finish() {
  rc=$?
  trap - EXIT
  for pair in 'f14r2n18 prefill' 'f14r2n19 decode'; do
    read -r node role <<<"$pair"
    srun --jobid=983290 -N1 -n1 -c1 --overlap --exact -w "$node" \
      bash -lc "docker logs codex-kvsruntime-$TAG-$role > '$ROOT/run/$TAG/$role.log' 2>&1 || true; docker stop -t 10 codex-kvsruntime-$TAG-$role >/dev/null 2>&1 || true" </dev/null || true
  done
  if (( rc == 0 )); then
    if [[ "$PROFILE" == raw ]]; then
      python3 "$ROOT/vllm028/verify_native_pd.py" \
        "$ROOT/run/$TAG/results.json" \
        "$ROOT/run/$TAG/prefill.log" "$ROOT/run/$TAG/decode.log" \
        > "$ROOT/run/$TAG/verified.json" || rc=4
    else
      python3 "$ROOT/vllm028/verify_pd_logs.py" \
        "$ROOT/run/$TAG/results.json" \
        "$ROOT/run/$TAG/prefill.log" "$ROOT/run/$TAG/decode.log" \
        > "$ROOT/run/$TAG/verified.json" || rc=4
    fi
  fi
  echo "$rc" > "$ROOT/run/$TAG/exit-code"
  echo "P/D smoke exit=$rc logs=$ROOT/run/$TAG"
  exit "$rc"
}
trap finish EXIT
for pair in 'f14r2n18 prefill' 'f14r2n19 decode'; do
  read -r node role <<<"$pair"
  echo "Launching $PROFILE/$role on $node"
  srun --jobid=983290 -N1 -n1 -c4 --overlap --exact -w "$node" \
    bash "$ROOT/vllm028/launch_pd.sh" "$role" "$TAG" "$PROFILE" </dev/null
done
srun --jobid=983290 -N1 -n1 -c1 --overlap --exact -w f14r2n18 \
  bash -c 'set -e; for spec in f14r2n18:18660 f14r2n19:18661; do ready=0; for n in $(seq 1 100); do if curl -fsS --max-time 2 "http://$spec/health" >/dev/null 2>&1; then ready=1; break; fi; sleep 3; done; if (( !ready )); then echo "NOT_READY $spec"; exit 3; fi; echo "READY $spec"; done' </dev/null
srun --jobid=983290 -N1 -n1 -c1 --overlap --exact -w f14r2n18 \
  python3 "$ROOT/vllm028/check_pd.py" http://f14r2n18:18660 http://f14r2n19:18661 \
  http://f14r2n18:19660 "$ROOT/run/$TAG/results.json" </dev/null
# Copy logs in finish() before checking the detailed event counts.
echo "P/D smoke completed successfully for $PROFILE"
