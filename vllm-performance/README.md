# KVServe vLLM Performance

This is the integrated Mooncake Store benchmark on HYGON vLLM 0.28.1, sourced
from the validated Store revision `a5a42c367937cffc3838aa4a8e22e6dafc1abc69`.
It serves Qwen3-8B BF16 at TP1 on one gfx936 DCU. Both scenarios replay the same
session trace against all selected arms and report request throughput, TTFT,
cache restores and historical tokens recomputed.

| Scenario | Workload and validation |
|---|---|
| `ssd` | Same-node NVMe KV offload. The vLLM Mooncake Store connector drives a local `O_DIRECT` backend. Each comparison requires physical NVMe read evidence. |
| `hbm` | A fixed 24 GiB physical KV budget. Raw uses the vLLM BF16 prefix cache. Compressed arms share the budget between active BF16 pages, compressed residents, codec workspace and metadata. Compressed residents use LRU. |

## Run

Open a shell on your allocated SCNet compute node. Select an idle physical HCU.
The pinned vLLM image must be installed locally
(`kvserve-dcu:0.28.1-gfx936-sdp-native-20261103-v23`). The default weights are at
`/public/share/rogon_admin/models/Qwen3-8B`. The versioned INT4 Store archive
under `/public/share/rogon_admin/vllm-performance-dependencies` also contains
the fixed replay trace. SSD needs Docker volumes on local NVMe
(`/data/docker`). The default ports are 18460 and 28551–28553. Run one suite per
node at a time. SCNet Docker requires the writable benchmark work directory
under your own home directory.

```bash
cd /public/share/rogon_admin/vllm-performance
export KVSERVE_GPU=0  # change to your allocated idle physical HCU index
WORK="$HOME/kvserve-vllm-$(date +%Y%m%d-%H%M%S)"
bash run.sh prepare "$WORK"
bash run.sh benchmark "$WORK" ssd ssd-c8-01 8
bash run.sh compare "$WORK" ssd ssd-c8-01
```

For the HBM scenario, replace `ssd ssd-c8-01` with `hbm hbm-c8-01` in both
commands. The default `ssd` and `hbm` suites run Raw, fused INT4 and
Hadamard + MixHQ 4-bit + BitPack4. Use `ssd-basic` or `hbm-basic` in the
benchmark command to reproduce the historical Raw vs INT4 comparison.
Use a fresh tag for each run. Select `16` to run C16, or add `--dry-run` to print
the launch command. The suite stops its own Docker containers and removes its
own SSD volumes. It leaves the Slurm allocation alone.

The report is written to `$WORK/store/workload/<tag>-<scenario>-compared.json`.
Per-request records and service logs are under `$WORK/store`. Set `KVSERVE_MODEL_DIR`,
`KVSERVE_STORE_HANDOFF_DIR` or `KVSERVE_OPERATORS_ROOT` to use equivalent
checkpoints, dependencies or a different shared operator source checkout.

## Operator coverage

The MixHQ performance arm compiles the shared HIP Hadamard, MixHQ and BitPack4
sources under `kvserve/operators/team/operators`, or the same operator directory
from the SCNet SGLang delivery when using the standalone shared folder. The vLLM
Store adapter loads those binaries for KV encoding and recovery. Preparation
records source and binary SHA-256 hashes in the work directory. The fused INT4
arm retains its original kernel and native submission path for reproducibility.

This Store integration uses BF16 D128 pages and fixed-size payloads. The
SGLang Qwen3.8 profile uses D256 FP8 pages, separate QSA/GDN state, and a
different MixHQ + LC packet layout. Running that full profile in vLLM requires
a hybrid-cache connector and matching packet and restore bindings.

## Historical performance

Previously measured at C8 with 32 timed requests per arm. The MixHQ arm
completed separate SSD and HBM integration smokes. Its paired speedup can be
measured with the default suites above.

| Scenario | Raw to fused INT4 throughput (req/s) | Raw to fused INT4 median TTFT |
|---|---:|---:|
| NVMe SSD | 0.407 to 1.025 (2.52×) | 10.20 s to 2.78 s (3.67×) |
| Fixed 24 GiB HBM | 0.667 to 2.156 (3.23×) | 5.73 s to 1.91 s (3.00×) |

[Observed SSD comparison](evidence/ssd-nvme-odirect-paired-20261118.json) ·
[Observed HBM comparison](evidence/hbm-24gib-lru-paired-20261118.json) ·
[SSD MixHQ integration smoke](evidence/ssd-hadamard-mixhq-bitpack-smoke-20261118.json) ·
[HBM MixHQ integration smoke](evidence/hbm-hadamard-mixhq-bitpack-smoke-20261118.json)
