# TP8+TP8 P/D 交付预设

在 SCNet 两节点上各用 8 张 DCU，Prefill 和 Decode 都以 TP8、EP8 启动。使用交付固定的 Qwen3.8 权重、HYGON SGLang 0.5.18 镜像和 Mooncake。两台机器需要预装镜像和模型，并能读取同一路径的交付目录。

```bash
cd /public/share/rogon_admin/KVServe_DCU_Release
JOB_ID='<已分配两台各 8 卡的 Slurm 作业号>'
RUN_ID=$(date +%Y%m%d-%H%M%S)
bash benchmarks/pd/run.sh --tp 8 --job-id "$JOB_ID" \
  --tag "pd8-$RUN_ID" --workdir "/dev/shm/kvserve-pd8-$RUN_ID" --execute
```

`--tp 8` 自动进入成对测试，默认先 `raw` 后 `kvserve`。去掉 `--execute` 只生成 `PLAN.json`。`--group raw` 或 `--group kvserve` 只跑一组，`--pd-order kvserve-first` 可反序复测。也可显式写 `--compare --tp 8`。

| 配置 | `--tp 8` 默认值 |
|---|---|
| 节点、卡 | `f14r2n18` Prefill、`f14r2n19` Decode，各用卡 `0,1,2,3,4,5,6,7` |
| NUMA | 两端都按卡序 `0,3,2,1,4,7,6,5` |
| 四 HCA | 每端 GPU 0–1 → `shca_0`，2–3 → `shca_1`，4–5 → `shca_2`，6–7 → `shca_3` |
| 请求 | 总输入 32,768 token，共享前缀 32,640 token，每条新增 128 token，输出 4 token |
| 并发和波次 | 40 并发，建立前缀后预热 6 波，正式计时 4 波，每组计 160 条请求 |
| 计算和传输 | Prefill / Decode Graph 均关闭，Decode 缓存关闭；KVServe 用 selected153、packet127、bulk256 和前缀帧复用 |

更换节点或卡顺序时，需显式提供两端的 NUMA 和 `--pd-ib`，并检查 `--prefill-ip`、`--decode-ip`。`--pd-ib` 可用一个 HCA 名称，或用带引号的 JSON 为每个逻辑 GPU 指定一个 HCA。同一张映射用于两端；节点拓扑不同的场景应先校验映射。改动默认长度、并发、预热、Graph 或网络的结果应单独记录。旧入口和 P/D `--compare` 的 TP2 默认口径保持不变，Store 继续沿用原有 TP4 预设。

## 运行时与验收

- KVServe 组的 P 和 D 从同一镜像挂载同一份 Python 文件，启动时通过 `KVSERVE_PD_ROLE` 选择 Prefill 或 Decode 的执行路径。`PD_CODE_RECEIPT.json` 记录公共挂载及两端实现的哈希，`PD_CODE_CHECK.json` 记录实际容器的镜像、挂载和回执是否一致。
- TP8 仍然是每 rank 一个 256 维 FP8 KV head。rank 0–3 对应逻辑 head 0，rank 4–7 对应 head 1。每层每页 QSA 的 2,048 个 BF16 元素使用现有 packet127 INT4 路径。
- TP8 GDN recurrent state 每 rank 的每槽形状为 `[6,128,128]`，共 36 层、每层每槽 768 个量化组。压缩了卷积状态时，Decode 必须完成 recurrent 与卷积的 native 恢复，才允许继续。只恢复 recurrent 的旧批量分支继续用于无压缩卷积状态的情况。
- 实测验收检查每波在八个 rank 的 Prefill 同批、实际 FP8／QSA／GDN 传输和恢复、完整 GDN 卷积恢复、bulk／前缀复用和输出计数。`PLAN.json`、`QUALIFICATION.json`、`E2E_CHECK.json` 与两端日志保存在工作目录。两组通过后生成 `COMPARISON.csv` 和 `RESULTS.json`。
- 四块 HCA 的共享列表及 508＋4 页实验分帧曾出现坏帧，交付预设使用每 GPU 单 HCA 的映射和 256 页帧。

## 实测基准

两次独立启动交换组顺序，命令和测试配置相同。八个正式波次的 KVServe 整波耗时都低于对应 Raw。复跑 Raw 的一波为 30.53 s，保留在整轮统计中，稳定收益参考逐波中位数。

| 先运行的组 | 整波中位数 Raw → KVServe | 整轮输出吞吐 Raw → KVServe | 整轮 TTFT P95 Raw → KVServe |
|---|---:|---:|---:|
| KVServe | 8.55 → 3.44 s | 18.28 → 44.95 token/s | 7.49 → 2.27 s |
| Raw | 8.51 → 3.44 s | 11.32 → 35.91 token/s | 24.07 → 2.29 s |

整波中位数加速 2.47–2.49×，实传字节缩小约 5.05×。320 条正式 KVServe 请求无坏帧和连续 0 的输出异常；首 token 与 Raw 一致 319/320，4 token 序列完全一致 14/320。结果衡量此工作负载下整套方案的性能，模型质量仍需单独验证。

原始实验和报告在 SCNet `/public/share/rogon_admin/.kvserve-tp8-pd-runs-20261201/` 的 `p40a`、`p40b` 子目录。随包的 `docs/results/TP8_PD_20261201.json` 保存两次实测摘要和当时实验清单哈希。
