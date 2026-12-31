# KVServe DCU 交付

面向 Qwen3.8 和 HYGON SGLang 0.5.18，提供 P/D 分离、SSD L3 缓存恢复和 HBM＋CPU 缓存扩容三个 Raw／KVServe 对照测试。

## 开发与交接

| 阅读材料 | 内容 |
|---|---|
| [GLM 5.3 Flash 适配指南](GLM_5_3_FLASH_PORTING.md) | 先定整包约 5–6×，再把编解码往返推到 70–120 GB/s，验证三场景收益后做质量搜索 |
| [KVServe 优化经验](OPTIMIZATION_GUIDE.md) | 主 KV、QSA、GDN 算子，P/D 批量传输与前缀复用，SSD 和 HBM＋CPU，以及 TP8 形状适配 |
| [TP8 八卡适配经验](OPTIMIZATION_GUIDE.md#五tp8-八卡适配经验) | 主 KV／QSA 与 GDN 形状、P/D 完整恢复和四 HCA、SSD owner 与扩容负载 |
| [36→65→67 GB/s 历史调优记录](docs/results/opt75.md) | D128 到 D256 的实测、优化步骤及配对口径 |
| [KVServe Quality Evaluation](quality-evaluation/README.md) | 在交付版 SGLang 上运行 GPQA、AIME 和 OpenMRCR 的固定压缩配置 |
| [vLLM Performance](vllm-performance/README.md) | vLLM 0.28.1 的 P/D 分离、SSD L3 恢复与 HBM＋CPU 扩容，以及共用 HIP 算子 |
| [KVServe-Agent 搜索指南](kvserve-agent/README.md) | 搜索 Step5 的 4.5× 到 5.845× KV 压缩配方，默认 HotpotQA，可切换 HumanEval 或 OpenMRCR |
| [Step5 单卡压缩算子](kvserve/operators/step5/README.md) | gfx936 上的 4K 整包与 128K 分片编解码，含 HIP 源码、预编译库、Python 接口和自测 |

仓库包含交付源码、预编译算子、固定测试输入和结果。固定镜像与模型权重由运行环境提供。首次部署从镜像说明和以下启动命令开始。

## 1. 八卡测试怎么跑

先在 SCNet 分配对应的 Slurm 作业。运行节点需要预装固定镜像并能读取模型权重。P/D 两端还需要从同一路径读取交付目录。 [镜像准备](images/README.md)

| 场景 | 作业资源 | 八卡复现配置 |
|---|---|---|
| P/D 分离 | 两台节点，每台 8 卡、4 HCA | 32K 总输入，40 并发，输出 4 token，两端关闭 Graph。 [P/D 操作与实测](docs/PD_TP8.md) |
| SSD L3 | 单节点 8 卡，本地 NVMe | 64K 历史，8 并发，输出 16 token。 [Store 操作与实测](docs/STORE_TP8.md) |
| HBM＋CPU | 单节点 8 卡 | 128K 历史，16 并发，输出 16 token，自然 LRU。 [Store 操作与实测](docs/STORE_TP8.md) |

填入对应场景的 `JOB_ID`，从下列命令中选择一条。

```bash
cd /public/share/rogon_admin/KVServe_DCU_Release
JOB_ID='<Slurm 作业号>'

# P/D 分离
bash benchmarks/pd/run.sh --tp 8 --job-id "$JOB_ID" \
  --workdir "/dev/shm/kvserve-pd8-$(date +%Y%m%d-%H%M%S)" --execute

# SSD L3
bash benchmarks/ssd_l3/run.sh --tp 8 --concurrency 8 --job-id "$JOB_ID" --execute

# HBM＋CPU 扩容
bash benchmarks/hbm_cpu_offload/run.sh --tp 8 --node f14r2n19 --job-id "$JOB_ID" --execute
```

SSD 示例单选已实测的 C8，省略 `--concurrency` 会依次跑 C8 和 C16。Store 默认使用 `f14r2n18`，扩容示例使用实测节点 `f14r2n19`。两条 Store 命令若使用同一节点，请顺序运行。

## 2. 计划、结果和常用参数

默认先跑 Raw 再跑 KVServe，每组正式计时 4 波。P/D TP8 先建立共享前缀并预热 6 波，Store 先为各会话冷建历史。Store 的 Prefill Graph 关闭，Decode breakable Graph 开启。

| 要做什么 | 参数或文件 |
|---|---|
| 先确认配置 | 去掉 `--execute`，只生成 `PLAN.json` |
| 复查单组 | `--group raw` 或 `--group kvserve` |
| 调整配置 | 各场景脚本的 `--help`。Store 可用 `--rounds 1` 只计时一波 |
| 保存结果 | Store 默认写执行节点的 `/dev/shm`。用 `--workdir` 指定交付目录之外的新共享绝对路径，可长期保留 |
| 查看配对结果 | `COMPARISON.csv` 和 `RESULTS.json` |
| 查看单组验收 | 工作目录下各组的 `QUALIFICATION.json` 和执行日志 |

兼容预设仍可通过 Store 的 `--tp 4` 或 `--compare`，以及 P/D 的 `--compare --tp 2` 使用。Store TP4 为 64K 历史、C8/C16。P/D TP2 为 64K 总输入、C20。 [P/D 完整输入与长前缀](docs/PD_FULL_INPUT.md)

## 3. 八卡实测汇总

2026-12-01 配对实测。P/D 在两台节点各用 8 卡，两个 Store 场景各用单节点 8 卡。各组正式计时 4 波。

| 场景 | 实测负载 | 整轮输出 Raw → KVServe（token/s） | 吞吐倍数 | TTFT P50 降幅 | TTFT P95 降幅 |
|---|---|---:|---:|---:|---:|
| P/D 分离（KVServe 先跑） | 32K/C40 | 18.28 → 44.95 | **2.46×** | 69.1% | 69.6% |
| P/D 分离（Raw 先跑） | 32K/C40 | 11.32 → 35.91 | **3.17×** | 68.8% | 90.5% |
| SSD L3 | 64K/C8 | 5.41 → 27.89 | **5.16×** | 84.6% | 82.1% |
| HBM＋CPU 扩容 | 128K/C16 | 2.00 → 28.84 | **14.43×** | 89.0% | 94.1% |

吞吐倍数和 TTFT 降幅均以同一行的 Raw 为基准。整轮输出吞吐覆盖全部正式波次。P/D 的两次复测交换组序，Raw 先跑的一次含较慢波次，保留在整轮统计中。

[P/D 八卡配对明细](docs/results/TP8_PD_20261201.json) · [SSD 与扩容八卡配对明细](docs/results/TP8_STORE_20261201.json)

## 4. 交付自检与源码入口

```bash
python3 -B benchmarks/verify_package.py   # 校验源码、算子库与 Raw 兼容桥
python3 -B benchmarks/check_delivery.py   # 回归检查
```

需要检查镜像归档时，给 `verify_package.py` 加 `--images`。`benchmarks/verify_release.py` 可核对单场景启动计划。已分配节点上可运行 `benchmarks/audit_package_cpu.py` 检查配对启动参数和挂载。

| 内容 | 入口 |
|---|---|
| 运行时集成和验收范围 | [集成说明](docs/INTEGRATION.md) · [验收说明](docs/ACCEPTANCE.md) · [Raw 基线](docs/RAW_BASELINE.md) |
| 算子和加载映射 | [现役算子](docs/ACTIVE_PATHS.md) · [运行时文件映射](kvserve/FILE_MAP.json) |
| 测试脚本和固定输入 | `benchmarks/` 和 `benchmarks/data/` |
| 交付版本和文件哈希 | [MANIFEST.json](MANIFEST.json) |

