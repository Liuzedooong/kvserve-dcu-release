# Qwen3.8 P/D 分离 FP8 KV 压缩算子交接

本文记录带 Hadamard 的历史 D256 路径。当前 selected153 的压缩、解压和聚合往返实测见 [现役算子](ACTIVE_PATHS.md#fp8-算子吞吐实测)。

共享交付目录为 `/public/share/rogon_admin/KVServe_DCU_Release`。这份文档用于继续优化 P/D 分离的主 KV 压缩和解压算子。主 KV 从 **FP8 E5M2** 页读入，依次做**带符号 Hadamard 变换、MixHQ 分档量化、LC 无损编码**，解压后写回 FP8 E5M2 页。

## P/D 实测压缩配置

**K 和 V 均使用高档 3 个量化级、低档 2 个量化级，分别至少需要 2 bit 和 1 bit 表示。** 每个全注意力层的两个 KV head 中，一个用高档，一个用低档，按 `kvserve/adapters/common/qwen_mixhq_profile.py` 的固定表分配。

算子生成 `uint8` 量化码及 BF16 最小值和步长。最终帧大小由 LC 编码结果决定。K 在每个通道的连续 256 个 token 上共用一组量化参数，V 在每个 token 的 256 个通道上共用一组。启动时按实际 KV head 加载固定表，请求 ID 可以正常生成。TP2 的 rank 0/1 对应 head 0/1。

QSA 和 GDN 分别走 P/D 的辅助状态路径。本文的算子吞吐和 **5.49×** 压缩比只统计主 KV。

## 默认入口和源码

| 位置 | 用途 |
|---|---|
| `benchmarks/run.py pd --pd-codec release` | 选择本文的历史 D256 算子 |
| `kvserve/adapters/pd/lc-overlay/qwen_d256_service.py` | 调用原生算子、轮换缓冲和完成确认。融合 K 可直接传空的中间缓冲指针 |
| `kvserve/operators/pd/d256/` | `fused-page-base.hip` 负责量化前端，`encode.hip` 负责 LC 和组帧，`restore.hip` 负责融合解码和写回 |
| `kvserve/native/pd/d256/` | 默认加载的实测二进制，哈希见源码目录的 `PROVENANCE.json` |

**压缩。** 分页读取 E5M2 字节时，有限值左移 8 位按 FP16 位型展开，再在寄存器中转 FP32。Hadamard 每级仍按 BF16 舍入，Inf、NaN 走参考转换。K 以 512 线程协作完成四页的变换和按特征量化，V 保留按 token 的融合量化。量化整数码直接进入 LC，BF16 仅用于舍入和最小值、尺度等元数据。LC 用短扫描计算块偏移，再按已有帧格式组装 K/V。 [ONNX E5M2 格式](https://onnx.ai/onnx/technical/float8.html)

**解压。** 完整压缩页在 GPU 上扫描帧头偏移，融合 LC 解码、反量化、逆 Hadamard 和 FP8 分页写回。短尾页和原始块回退由原有处理路径覆盖。P/D 默认使用直接提交。单算子诊断里的压缩 Graph 与 SGLang 的模型 Graph 是独立配置。

## 复测

先确认所用卡空闲。现有作业 `983290` 持有两个节点，验证脚本使用 `srun --overlap` 借用资源。

### 单卡算子

先物化一份 P/D 计划。这一步只复制启动配置和算子库。以下命令从交付目录运行，`WORK` 指向远端新的工作目录。

```bash
python3 -B benchmarks/run.py pd --job-id "$JOB_ID" \
  --node "$PREFILL_NODE" --decode-node "$DECODE_NODE" \
  --pd-codec release --tag fp8-codec-check --workdir "$WORK/pd"

FIXTURE=/public/share/rogon_admin/KVServe_DCU_Validation/fp8/fixture/qwen-d256-fp8-fixture.pt
bash benchmarks/pd/verify_fp8_codec.sh "$JOB_ID" "$NODE" "$CARD" \
  "$WORK/pd" "$FIXTURE" --expect-fused > "$WORK/fp8-codec.json"
```

`--iterations` 调节稳态采样次数。报告同时给出压缩、解压和往返 P50/P95、12 组动态页的帧与写回哈希、多个请求 ID 的一致性、坏帧头检查、显式 K 缓冲大小及三个原生库的 SHA-256。用 `--rank 1` 可在同一张卡上验证第二个 KV head。做性能对照时在同卡先跑旧版本，把它的 JSON 放入候选计划目录，然后加 `--baseline /capture/旧结果文件.json` 验证逐字节一致。

### 本次验收

- P/D 算子回归比较了发布版和上版的 12 组动态页、短尾页、轮换缓冲及坏帧。新版本已实际调用 K 融合内核，显式 K 中间缓冲为 0 字节。
- LC 短扫描另有 21 组边界校验，覆盖原始块回退、不同块数、尾部对齐与写入边界。

验收范围为单卡算子与静态启动配置。单卡对照数据在实测记录的 `release_direct_operator` 字段。 [实测记录](results/fp8_codec_handoff.json)

### 重编译与 profiler

在清单指定的 DTK 镜像内执行 `bash kvserve/operators/pd/d256/build.sh <新输出目录>`。先比对 SHA 和帧，再用新副本做测试。需要核对重叠时，使用 `hipprof --hip-trace --trace-args --stats` 采集内核开始和结束时间。计数器用 `--pmc`、`--pmc-read` 和 `--pmc-write` 单独采。计数器模式会干扰并行调度，K/V 的重叠量取活动 trace。

## 实测与优化判断

单位按 **16.5 MiB 原始 FP8 主 KV** 的实际字节计。12 层、44 页，K 为 token-major，V 为 channel-major。每个方向和往返均以一次原始数据大小作为分子，包含主机完成确认。压缩比 **5.49×**，数据和旧版逐字节一致。

交付默认路径的单卡复测包含 Python 调用、完成等待和默认日志开销。两组均使用相同样本及计时脚本。

| 阶段 | 上一版 d815de8 P50 / GB/s | 本次交付 P50 / GB/s | 吞吐变化 |
|---|---:|---:|---:|
| 压缩 | 716.25 µs / 24.16 | **538.22 µs / 32.15** | **1.33×** |
| 解压 | 581.10 µs / 29.77 | **476.84 µs / 36.28** | **1.22×** |
| 往返 | 1299.10 µs / 13.32 | **1017.77 µs / 17.00** | **1.28×** |

### 优化前的 BF16 / FP8 分阶段对照

同一张 DCU 上采集 48 次 GPU 活动，取各阶段 P50。BF16 样本为 8 层、32 页、16 MiB，FP8 样本为 12 层、44 页、16.5 MiB。两条路径的配置和元素数不同。分页和变换阶段按对应 K 或 V 的原始字节计算 GB/s，LC 按输入的 `uint8` 量化码字节计算，组帧按实际输出帧字节计算。 [分阶段测量记录](results/pd_fp8_bf16_stage_comparison.json)

| 压缩阶段 | BF16 耗时 / 吞吐 | FP8 耗时 / 吞吐 | FP8 元素或码吞吐 / BF16 |
|---|---:|---:|---:|
| K 分页读取＋Hadamard＋量化 | 81.28 µs / 103.21 GB/s | 166.88 µs / 51.84 GB/s | **1.00×** |
| V 分页读取＋Hadamard＋量化 | 86.40 µs / 97.09 GB/s | 133.28 µs / 64.91 GB/s | **1.34×** |
| K 的 LC 编码 | 17.44 µs / 240.51 GB/s | 28.16 µs / 307.21 GB/s | **1.28×** |
| V 的 LC 编码 | 21.36 µs / 196.37 GB/s | 25.60 µs / 337.93 GB/s | **1.72×** |
| 偏移扫描＋组帧，GPU 时间合计 | 12.96 µs / 242.85 GB/s | 39.20 µs / 80.43 GB/s | — |

| 解压阶段 | BF16 耗时 | FP8 耗时 |
|---|---:|---:|
| 帧头偏移扫描 | 5.12 µs | 6.08 µs |
| LC 解码＋反量化＋逆 Hadamard＋分页写回 | 100.00 µs | 290.56 µs |

老版 FP8 的 K/V 前端实测重叠为 0，BF16 约为 80 µs。按元素数折算后，FP8 的 K 前端与 BF16 持平，V 前端和两路 LC 编码更快。组帧 GPU 工作时间多出约 26 µs，解压差距主要在融合解码与写回。上面的阶段耗时含并行部分，整链路时延以单独的墙钟测量为准。

### 后续优化诊断

以下是相同样本的独立压缩 Graph 诊断。复用 BF16 原生提交的实验组合达到约 **436 µs、39.7 GB/s** 压缩。活动 trace 确认 K/V 实际重叠。

| 诊断 | 实测与选择 |
|---|---|
| K/V 并行争用 | K 变换、V 前端单跑约 94/131 µs，并行约 202/210 µs，重叠约 200 µs。约 104 µs 的向量算术压力把它们拖到 188/234 µs，约 101 µs 的拷贝压力拖到 174/211 µs |
| 硬件计数器 | K、V 的向量指令发射率约为纯算术探针的 98% 和 96%。单跑 HBM 读写约 298/131 GB/s，同卡流式拷贝约 1.30 TB/s。向量执行供给更紧，访存也有影响 |
| E5M2 展开 | 寄存器位型展开通过全部有限码型组合、含 Inf/NaN 组合和真实页的字节校验。单独引入这项时，完整压缩 P50 约 435 µs |
| K 融合 | 1024 线程方案有 VGPR 溢出，整链路变慢。512 线程配合两组归约和编译期展开能移除 16.5 MiB 显式缓冲，仍有编译器私有暂存。在独立 K 的实验计数中，拆分版读写合计约 49.7 MiB，编译期展开的融合版约 53.7 MiB。融合释放了显式缓冲，但私有暂存仍需要优化 |
| V 读取和蝶形 | 测过共享内存重排、128/256/512 线程和带符号打包蝶形。收益随并行调度变化，保留端到端稳定的组合 |
| LC 组帧 | 在相同前端下，短扫描把 K/V 偏移扫描＋组帧的 GPU 耗时合计从约 38.8 降到 35.8 µs。BF16 原样内联前缀和、分波组帧以及调整组帧 CTA 的方案缺乏稳定收益，保留 256 线程组帧 |

**下一步。** 100 GB/s 对应每方向约 **173 µs**。优先看 K 融合中的私有暂存和高 VGPR 压力，以及完整解压内核中的逐级 BF16 舍入及分页写回。把更快的候选放回同样的 K/V 并行调度复测，核对整链路和每路实际重叠。

样本、压力测试脚本、24 轮活动 trace、硬件计数器摘要和 LC 配对数据放在 `/public/share/rogon_admin/KVServe_DCU_Validation/fp8`。`SHA256SUMS` 可校验样本和压力探针。复跑使用 `bash run-pressure.sh "$JOB_ID" "$NODE" "$CARD" "$WORK/pressure" trace`，末尾也可选 `pmc`、`pmc-read` 或 `pmc-write`。交付源码只包含本次启用的路径。
