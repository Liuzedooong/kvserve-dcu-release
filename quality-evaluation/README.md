# KVServe Quality Evaluation

Evaluate Qwen3.8 Flash Next W4A8 with the same HYGON SGLang 0.5.18 image as the delivery package. Each run uses four DCUs on one node (TP4) and compares the fixed compression preset against a BF16 baseline on the same engine. [Delivery image setup](../images/README.md)

## Run

From the repository root on a SCNet compute node in an active Slurm allocation, pass the dataset name, four idle physical DCU IDs, and a writable absolute output path. The launcher reads the Slurm job information from the environment.

```bash
bash quality-evaluation/run.sh gpqa-diamond 0,1,2,3 "/public/share/rogon_admin/$USER-sglang-quality/gpqa"
```

Use `aime` or `openmrcr` with a separate output directory for either of the other datasets. The full set runs by default. Use `--limit N` for the first N items, or repeat the same command with the same output path to resume. The launcher prints the container name and output path. Read `report.json` when the run finishes.

The launcher uses the SCNet defaults below. On another system, set these variables to the corresponding copies.

| Variable | Default path and contents |
|---|---|
| `EVAL_COHORTS` | `/public/share/rogon_admin/kvsearch-fp8-e5m2-20261125/cohorts` contains a frozen `prepared.json` under each dataset directory. |
| `EVAL_PROMPTS` | `/public/share/rogon_admin/kvsearch-qwen38-v2/data` contains OpenMRCR conversations under `prompts/`. |
| `EVAL_MODEL` | `/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp` contains the model weights and tokenizer. |

On the login node, run `bash quality-evaluation/run.sh openmrcr --check` to verify the package, dataset files, and model fingerprints.

## Fixed compression presets

| Dataset argument | Frozen set | Main attention K/V |
|---|---|---|
| `gpqa-diamond` | 198 questions | Uniform 4-bit affine across the full prefill |
| `aime` | AIME 2025 I and II, 30 questions | Uniform 4-bit affine across the full prefill |
| `openmrcr` | 300 items | 4/2-bit MixHQ. The 4-bit tier covers the referenced conversation turn and required boundaries, then fills to 40% with the most recent tokens. Falls back to uniform 4-bit if the reference cannot be resolved or the required tokens exceed the budget. |

All three presets disable Hadamard, quantize K by channel and V by token, and use INT4 affine with a group size of 64 for GDN recurrent and convolution state. Auxiliary cache stays in its native format, and LC handles lossless encoding. The compressed arm encodes and restores the full prefill state before the first decode forward. The output directory contains per-item scores for both arms and per-rank restore records.
