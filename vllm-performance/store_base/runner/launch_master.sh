#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
source "$root/env.sh"
name=${1:?unique master container name}
: "${KVSERVE_RUN_ID:?Use the scenario runner}"
docker run -d --pull=never --name "$name" --restart=no --network host --ipc host \
  --label "org.kvserve.vllm-run=$KVSERVE_RUN_ID" --label scnet.role=vllm-mooncake-master \
  --memory=2g --cpus=4 \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  --entrypoint /bin/bash "$KVSERVE_VLLM_IMAGE" -lc \
  'chmod u+x /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master; exec /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master --rpc_port=28551 --metrics_port=28552 --http_metadata_server_port=28553 --logtostderr'
