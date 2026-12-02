# 八卡 SSD L3 与 HBM＋CPU 测试

从 SCNet 登录节点运行。分配须包含 `f14r2n18` 或 `f14r2n19` 的八张 DCU，卡号为 0–7。运行节点需要预装 [固定镜像](../images/README.md)，能读取交付配置里的 Qwen3.8 权重，并支持 Docker。SSD 场景使用该节点 Docker 数据目录下的 NVMe/XFS。

## 复现实测

```bash
cd /public/share/rogon_admin/KVServe_DCU_Release
JOB_ID='<Slurm 作业号>'

bash benchmarks/ssd_l3/run.sh --tp 8 --concurrency 8 --job-id "$JOB_ID" --execute
bash benchmarks/hbm_cpu_offload/run.sh --tp 8 --node f14r2n19 --job-id "$JOB_ID" --execute
```

- 两个脚本都默认按 Raw、KVServe 顺序跑配对，单节点 TP8/EP8，先冷建历史，每组正式计时 4 波。每条请求续写 500 个输入 token，再生成 16 个输出 token。Prefill Graph 关闭，Decode breakable Graph 开启。
- SSD 默认 64K 历史，依次跑 C8、C16。上例单选已实测的 C8。扩容默认 128K/C16，工作集约为原 TP4 64K/C16 的两倍。
- 节点默认 `f14r2n18`。用 `--node` 选择分配中的另一支持节点。若两条命令用同一节点，顺序运行，模型服务共用端口 18953。未给 `--job-id` 时读取 `SLURM_JOB_ID`。
- 去掉 `--execute` 只写 `PLAN.json`。`--group raw` 或 `--group kvserve` 可复查单路，`--rounds 1` 可缩成一个计时波，仍会完整冷建历史。`--help` 查看可用参数。
- 默认工作目录在**执行节点**的 `/dev/shm`，脚本会打印具体路径。用 `--workdir` 指向交付目录之外的新共享绝对路径，可从登录节点查阅并长期保留。配对成功后看 `COMPARISON.csv` 或 `RESULTS.json`，验收看各组 `QUALIFICATION.json` 和八个 rank 的日志。

## 两个场景的验收条件

| 场景 | 正式计时的缓存状态 | 核对证据 |
|---|---|---|
| SSD L3 | 每波前清活跃 HBM 和 Mooncake 内存副本 | 八个 rank 的屏障和磁盘副本 GET、每波物理块读计数 |
| HBM＋CPU | 历史冷建之后维持自然 LRU | 实际 CPU 恢复、每 rank CPU 池峰值、历史命中及重算 |

两组每 rank KV HBM 预算都是 12 GiB，扩容另有 16 GiB 的 CPU 缓存池。TP8 每 rank 仍保留一套 FP8 主 KV 和 QSA，GDN recurrent 与卷积分片减半。SSD owner 使用 28160–28167，四块 HCA 每两张卡共用一块。扩容使用 rank 本地 CPU 数据池。Raw 走原生 Store 路径和固定兼容桥，KVServe 使用 selected153 主 KV／QSA、GDN130 和 PLE 无损尾部。

## 2026-12-01 实测

| 场景 | 每组请求 | Raw / KVServe 整轮输出（token/s） | 吞吐加速 | TTFT P50 降幅 | TTFT P95 降幅 |
|---|---:|---:|---:|---:|---:|
| SSD 64K/C8（f14r2n18） | 32 | 5.41 / 27.89 | 5.16× | 84.6% | 82.1% |
| HBM＋CPU 128K/C16（f14r2n19） | 64 | 2.00 / 28.84 | 14.43× | 89.0% | 94.1% |

SSD 两组历史均完全命中。原生 GET API 活跃窗口加速 5.50×，GET 实传载荷缩小 5.22×。整轮统计保留较慢的首波。原 TP4 C8 的吞吐收益为 5.43×。TP8 C16 已核对启动命令。

扩容两组八个 rank 均实际读取 CPU 池。Raw 每 rank 峰值约 16.00 GiB，KVServe 最高 3.62 GiB。Raw 重算 265,216 个历史 token，KVServe 的 8,388,608 个历史 token 全部命中。吞吐按全部正式波的完整墙钟时间计算，含发生的恢复和重算。两场景分别完成一次四波配对。

[可核对的配对摘要、启动配置与源码哈希](results/TP8_STORE_20261201.json)

