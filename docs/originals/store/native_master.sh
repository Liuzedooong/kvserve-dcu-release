#!/bin/bash
set -euo pipefail
name=zedong-q38-bothgraph-master
if docker inspect "$name" >/dev/null 2>&1; then
 [[ "$(docker inspect -f '{{ index .Config.Labels "scnet.role" }}' "$name")" == qwen38-bothgraph-1125 ]]
 # A previous crashed client can leave Transfer Engine locations in the HTTP
 # metadata service. Each independent model case must start with fresh metadata.
 [[ -z "$(docker ps --filter label=scnet.role=qwen38-bothgraph-1125 --format '{{.Names}}' | grep '^zedong-q38-lcfull-ssd-' || true)" ]]
 docker stop -t 10 "$name" >/dev/null
 docker rm "$name" >/dev/null
fi
[[ -z "$(ss -Hltn 'sport = :28156')" ]]
docker run -d --pull=never --name "$name" --network host --label scnet.role=qwen38-bothgraph-1125 \
 --entrypoint mooncake_master sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5 \
 --rpc_address=0.0.0.0 --rpc_port=28156 --metrics_port=28114 --enable_http_metadata_server=true \
 --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=28195 --enable_offload=true \
 --default_kv_lease_ttl=1ms --default_kv_soft_pin_ttl=0ms --logtostderr=true
