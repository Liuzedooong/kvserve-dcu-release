#!/usr/bin/env bash
set -euo pipefail
[[ "$(hostname -s)" == f14r2n18 && "${SLURM_JOB_ID:-}" == 983290 ]]
name=codex-int4-mooncake-master-983290
image=kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23
if docker inspect "$name" >/dev/null 2>&1; then
  echo "Master container already exists; inspect it first." >&2; exit 2
fi
for port in 28551 28552 28553; do
  if ss -ltn "sport = :$port" | sed 1d | grep -q .; then
    echo "Port $port is busy." >&2; exit 2
  fi
done
docker run -d --name "$name" --restart=no --network host --ipc host \
  --label scnet.job=983290 --label scnet.role=int4-mooncake-master \
  --memory=2g --cpus=4 \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  --entrypoint /bin/bash "$image" -lc \
  'chmod u+x /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master; exec /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master --rpc_port=28551 --metrics_port=28552 --http_metadata_server_port=28553 --logtostderr'
