# KVServe vLLM Performance

The HYGON vLLM 0.28.1 delivery benchmarks the same three deployment scenarios
as the SGLang delivery. Each aligned preset compares BF16 Raw with the shared
HIP Hadamard + MixHQ 4-bit + BitPack4 pipeline. The vLLM integration uses
Qwen3-8B BF16, TP1 and gfx936.

| Scenario | vLLM implementation | Evidence checked |
|---|---|---|
| `pd` | One DCU on each of two nodes with the Mooncake P/D connector over TCP | Raw wire writes and matched compressed sends and restores |
| `ssd_l3` | One DCU with the Mooncake Store connector and a node-local NVMe `O_DIRECT` backend | Physical NVMe reads and the GPU codec used |
| `hbm_cpu_offload` | One DCU with a 24 GiB active KV budget and an actual Mooncake CPU RAM tier | CPU replica route, timed restores and equal memory budgets for both arms |

## Run

Run preparation on a compute node with the pinned Store/Prefill image,
`kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23`. Both P/D nodes must be
reachable via SSH and see the checkout and work directory at the same absolute
paths. The Decode node needs the pinned
`zedong/scnet-pd-stack:vllm028-kvserve-native-store-hook-20261104` image.
Each Store run also needs a writable Docker work directory under your own
SCNet home and an idle HCU. SSD requires Docker volumes on local NVMe
(`/data/docker`). The HBM + CPU preset allocates a 40 GiB host segment at C8
or 80 GiB at C16. Allow host memory for the segment and the model service.

```bash
cd /public/share/rogon_admin/vllm-performance
export KVSERVE_GPU=0  # set the allocated idle HCU for the Store scenarios
WORK="$HOME/kvserve-vllm-$(date +%Y%m%d-%H%M%S)"
bash run.sh prepare "$WORK"

# P/D separation. Use the two allocated hostnames and their HCU indices.
bash run.sh benchmark "$WORK" pd pd-01 \
  --prefill-host PREFILL_NODE --decode-host DECODE_NODE --prefill-gpu 0 --decode-gpu 0

# SSD L3 restore and HBM + CPU capacity expansion.
bash run.sh benchmark "$WORK" ssd_l3 ssd-01 8
bash run.sh compare "$WORK" ssd_l3 ssd-01
bash run.sh benchmark "$WORK" hbm_cpu_offload cpu-01 8
bash run.sh compare "$WORK" hbm_cpu_offload cpu-01
```

Use `--dry-run` to see the schedule without starting services. Use a fresh tag
for each benchmark. The Store service and master use ports 18460 and
28551–28553. P/D uses 18660, 18661 and 19660. The runners clean up their
own Docker containers and SSD volumes and leave the Slurm allocation alone.

P/D reports in `$WORK/pd-<tag>/RESULTS.json`. Store reports in
`$WORK/store/workload/<tag>-<scenario>-compared.json`. Both report
output token throughput and TTFT over the measured waves. Per-request records
and service logs are kept in the same work directory. P/D uses C1 by default
(C2 optional) with the Qwen3-8B connector's 64-page staging limit. Store
reuses the historical session trace from the pinned archive and supports C8
and C16. These are vLLM workloads for the three corresponding scenarios.

## Weights, operators and provenance

The model and archived Store/trace inputs are on SCNet at
`/public/share/rogon_admin/models/Qwen3-8B` and
`/public/share/rogon_admin/vllm-performance-dependencies`. Override these
with `KVSERVE_MODEL_DIR` and `KVSERVE_STORE_HANDOFF_DIR`.

The Store and P/D adapters load the same binaries built from
`kvserve/operators/team/operators`. A standalone shared checkout uses that
operator directory from the SCNet SGLang delivery. Preparation records source
and binary SHA-256 hashes. Set `KVSERVE_OPERATORS_ROOT` to use an equivalent
operator checkout.

The original integration revision is `a5a42c367937cffc3838aa4a8e22e6dafc1abc69`.
vLLM uses fixed BF16 D128 pages. The SGLang Qwen3.8 configuration uses D256
FP8, separate QSA/GDN state, MixHQ + LC packets and a native Mooncake SSD
direct-to-device path. The vLLM code uses TCP for P/D and an
`O_DIRECT` SSD backend with an explicit staging and restoration path.

The legacy `ssd-basic` and `hbm-basic` presets reproduce the earlier Raw
versus fused INT4 tests. `hbm-basic` uses an HBM-only pool. The historical
numbers below belong to those INT4 tests.

| Historical C8 comparison | Raw to fused INT4 throughput (req/s) | Raw to fused INT4 median TTFT |
|---|---:|---:|
| NVMe SSD | 0.407 to 1.025 (2.52×) | 10.20 s to 2.78 s (3.67×) |
| Fixed 24 GiB HBM only | 0.667 to 2.156 (3.23×) | 5.73 s to 1.91 s (3.00×) |

[SSD pairing](evidence/ssd-nvme-odirect-paired-20261118.json) ·
[HBM-only pairing](evidence/hbm-24gib-lru-paired-20261118.json) ·
[Historical MixHQ SSD smoke](evidence/ssd-hadamard-mixhq-bitpack-smoke-20261118.json) ·
[Historical MixHQ HBM-only smoke](evidence/hbm-hadamard-mixhq-bitpack-smoke-20261118.json)

The original operator kit also records the earlier
[dual-node P/D MixHQ smoke](https://github.com/Liuzedooong/kvserve-dcu-release/blob/main/kvserve/operators/team/evidence/pd-hadamard-mixhq-bitpack-20261118.json)
and [CPU-backed Store INT4 pairing](https://github.com/Liuzedooong/kvserve-dcu-release/blob/main/kvserve/operators/team/evidence/store-benchmarks/clean-1117-final-8.json).
They establish the historical integration paths. The new three-scenario presets
have separate launch and transport-evidence checks.
