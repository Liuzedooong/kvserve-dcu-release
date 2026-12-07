# KVServe 精度评测

使用与交付仓库相同的海光 SGLang 0.5.18 镜像和 Qwen3.8 Flash Next W4A8 权重，在单节点四张 DCU（TP4）上对比 BF16 Native 和压缩后的任务分数。镜像 ID 已固定。[交付镜像准备](../images/README.md)

## 启动

进入已有 Slurm 分配的计算节点，在本仓库根目录执行。传入数据集名、四张空闲卡的物理编号和结果目录。脚本从当前环境读取 Slurm 作业信息。

```bash
bash '精度evaluation/run.sh' gpqa-diamond 0,1,2,3 "/public/share/rogon_admin/$USER-sglang-quality/gpqa"
```

评测 AIME 或 OpenMRCR 时，把数据集参数分别换成 `aime` 或 `openmrcr`，并使用各自的结果目录。启动时打印容器名和结果路径，完成后查看 `report.json`。默认跑完整题单，可用 `--limit N` 只跑前 N 条。用原命令和原结果目录可续跑。

共享题单和模型可直接从 SCNet 默认路径读取。在其他环境运行时，用以下变量指向经过校验的相同文件，结果目录选择有写权限和暂存空间的位置。

| 变量 | 默认位置及内容 |
|---|---|
| `EVAL_COHORTS` | `/public/share/rogon_admin/kvsearch-fp8-e5m2-20261125/cohorts`，各数据集目录下的 `prepared.json` 是冻结题单 |
| `EVAL_PROMPTS` | `/public/share/rogon_admin/kvsearch-qwen38-v2/data`，其中 `prompts/` 存放 OpenMRCR 对话 |
| `EVAL_MODEL` | `/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp`，交付模型与 tokenizer |

可在登录节点用 `bash '精度evaluation/run.sh' openmrcr --check` 校验文件、题单和模型指纹。镜像按上面的交付说明准备。

## 固定配置

| 数据集参数 | 原题单 | 主注意力 K/V |
|---|---:|---|
| `gpqa-diamond` | 198 题 | 全 prefill 统一 4-bit affine |
| `aime` | AIME 2025 I/II，30 题 | 全 prefill 统一 4-bit affine |
| `openmrcr` | 300 条 | 按历史轮次定位做 4/2-bit MixHQ，40% token 用 4-bit，高档覆盖必保范围并按最近位置补齐。定位失败或超预算时回退统一 4-bit |

三个配置均关闭 Hadamard，K 按 channel 量化，V 按 token 量化。GDN recurrent/conv 使用 INT4 affine g64，辅助缓存保持原样，无损阶段沿用 LC。精度评测在第一次 decode forward 前进行一次完整 prefill 缓存的编解码与写回。每题照常评分，Native 和压缩组的逐题结果与各 rank 写回记录保存在结果目录。
