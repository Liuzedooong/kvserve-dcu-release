#!/bin/bash
set -euo pipefail
name=${1:?}
for port in 28156 28114 28195;do [[ -z "$(ss -Hltn "sport = :$port")" ]];done
docker run -d --pull=never --name "$name" --network host --label "scnet.role=${KVSERVE_ROLE:?}" \
 --entrypoint mooncake_master sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5 \
 --rpc_address=0.0.0.0 --rpc_port=28156 --metrics_port=28114 --enable_http_metadata_server=true \
 --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=28195 --enable_offload=true \
 --default_kv_lease_ttl=1ms --default_kv_soft_pin_ttl=0ms --logtostderr=true
