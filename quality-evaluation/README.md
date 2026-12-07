# KVServe Quality Evaluation

Evaluate Qwen3.8 Flash Next W4A8 on HYGON SGLang 0.5.18 or the original HYGON vLLM 0.28.1rc1 runtime. Each run uses four DCUs on one node (TP4) and compares the fixed compression preset against that engine's BF16 baseline. [SGLang image setup](https://github.com/Liuzedooong/kvserve-dcu-release/blob/main/images/README.md) and [vLLM image and runtime](vllm/README.md)

## Run

From the repository root on a SCNet compute node in an active Slurm allocation, pass the dataset name, four idle physical DCU IDs, and a writable absolute output path. The launcher reads the Slurm job information from the environment.

```bash
# SGLang
bash quality-evaluation/run.sh gpqa-diamond 0,1,2,3 "/public/share/rogon_admin/$USER-sglang-quality/gpqa"

# vLLM
bash quality-evaluation/vllm/run.sh gpqa-diamond 0,1,2,3 "/public/share/rogon_admin/$USER-vllm-quality/gpqa"
```

Run one command at a time on the same cards. For AIME or OpenMRCR, use `aime` or `openmrcr` and a separate output directory. The full set runs by default. Use `--limit N` for the first N items, or repeat the same command with the same output path to resume. The launcher prints the container name and output path. Read `report.json` when the run finishes.

SCNet also has a standalone copy at `/public/share/rogon_admin/quality-evaluation`. You can use the absolute launcher paths there.

The launcher uses the SCNet defaults below. On another system, set these variables to the corresponding copies.

| Variable | Default path and contents |
|---|---|
| `EVAL_COHORTS` | `/public/share/rogon_admin/kvsearch-fp8-e5m2-20261125/cohorts` contains a frozen `prepared.json` under each dataset directory. |
| `EVAL_PROMPTS` | `/public/share/rogon_admin/kvsearch-qwen38-v2/data` contains OpenMRCR conversations under `prompts/`. |
| `EVAL_MODEL` | `/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp` contains the model weights and tokenizer. |

On the login node, append `--check` after the dataset name in either launcher to verify the package, dataset files, model fingerprints, and the vLLM runtime files where applicable.

## Fixed compression presets

| Dataset argument | Frozen set | Main attention K/V |
|---|---|---|
| `gpqa-diamond` | 198 questions | Uniform 4-bit affine across the full prefill |
| `aime` | AIME 2025 I and II, 30 questions | Uniform 4-bit affine across the full prefill |
| `openmrcr` | 300 items | 4/2-bit MixHQ. The 4-bit tier covers the referenced conversation turn and required boundaries, then fills to 40% with the most recent tokens. Falls back to uniform 4-bit if the reference cannot be resolved or the required tokens exceed the budget. |

All three presets disable Hadamard, quantize K by channel and V by token, and use INT4 affine with a group size of 64 for GDN recurrent and convolution state. Auxiliary cache stays in its native format, and LC handles lossless encoding. The compressed arm encodes and restores the full prefill state before the first decode forward. The output directory contains per-item scores for both arms and per-rank restore records.

Both backends call `src/quality_codec.py::FixedCodec` and load the same `src/lc.so`. Presets, OpenMRCR routing, scoring, and byte accounting are also shared. The SGLang adapter operates on live prefill buffers. The vLLM adapter retains the original prefill capture and replay flow, then restores the compressed state before the first decode forward. These are quality evaluation paths. Compare each compressed score against its own engine's baseline.
