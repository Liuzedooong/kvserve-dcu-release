# HYGON vLLM Quality Evaluation

Run from the repository root on a SCNet compute node in an active Slurm allocation.

```bash
bash quality-evaluation/vllm/run.sh gpqa-diamond 0,1,2,3 "/public/share/rogon_admin/$USER-vllm-quality/gpqa"
```

Select `gpqa-diamond`, `aime`, or `openmrcr` and four idle physical DCU IDs. Use a separate absolute output directory for each engine and dataset. The launcher writes `report.json` with vLLM BF16 Native and compressed scores. Restart with the same command to resume completed batches.

The launcher needs the HYGON vLLM 0.28.1rc1 DTK26041 Docker image pinned in [release.json](release.json). On SCNet it mounts the retained runtime from `/public/share/rogon_admin/kvsearch-qwen38-v2/tool/environment`. Set `EVAL_HCU_ENV` to a copy of that directory on another system. The root must contain `runtime/` and `vendor/`. The [main evaluation README](../README.md) lists the shared datasets, model, and fixed presets.

Use `bash quality-evaluation/vllm/run.sh gpqa-diamond --check` to validate inputs and runtime source hashes without starting a model. The vLLM prefill capture and replay adapter uses the same quantization, tier selection, and LC library as the SGLang evaluation. The adapter adds temporary staging, so its timings describe this evaluation workflow.
