# 验收范围与记录入口

## 已完成的硬件实测

2026-11-29至30日，整理前的同一套算子与运行路径通过三个场景、10组分路、544个正式请求。每组四波，Decode非投机breakable graph开、Prefill graph关，旧HYGON SGLang0.5.18。原始源码清单哈希为 `a8ba88be0b847256e091a07a6cbf2ac6802bb8f3d43172f28decf39f6e84da48`。

| 场景 | 规模 | RAW输出token/s | KVServe输出token/s |
|---|---|---:|---:|
| P/D | 64K总输入，共享65408前缀＋128新增，20并发，输出4；两节点各TP2 | 14.48 | 37.46 |
| SSD L3 | 64K历史＋500新增，8并发，输出16；单节点TP4 | 6.23 | 33.81 |
| SSD L3 | 同上，16并发 | 7.00 | 37.17 |
| HBM＋CPU | 64K历史＋500新增，8并发，输出16；单节点TP4 | 9.24 | 54.69 |
| HBM＋CPU | 同上，16并发 | 10.71 | 48.63 |

Store每卡HBM12GiB，CPU场景每卡CPU池16GiB。RAW保持干净兼容版本。各组输入哈希匹配，客户端缓存计数未显示历史重算；KVServe另外核验实际new forward token数。SSD正式每波有disk-only及块读取证据。HBM8两路均显存命中、CPU读取为0；HBM16存在CPU恢复。实际graph使用、接口时间与端到端时间分开记录。

原始测量名称为 `raw`／`lc`。本次将公开测试组与展示汇总改成 `raw`／`kvserve`，内部编解码标识和历史证据保持原样。全部数值、请求数和时间戳不改写。

## TP8 P/D 验收

2026-12-01 在两节点各 8 卡、每端每两个 rank 绑定一个 HCA 的环境，完成 32K/C40、输出 4、两端关图的两次独立配对复测，并交换运行顺序。320 条正式 KVServe 请求覆盖 2,560 次完整 GDN 卷积恢复，无坏帧和连续 0 的输出异常。整波耗时中位数加速 2.47–2.49×，首 token 一致 319/320，4 token 序列完全一致 14/320。见 [TP8 入口和数据](PD_TP8.md)。交付接入验证单独记录，历史 TP2／Store 实测保留原有口径和源码记录。

## TP8 Store 验收

2026-12-01 两个单节点 TP8 预设均已完成 Raw／KVServe 配对，每组计时四波。

| 场景 | 正式请求／组 | 整轮输出吞吐加速 | TTFT P95 降幅 |
|---|---:|---:|---:|
| SSD L3 64K/C8 | 32 | 5.16× | 82.1% |
| HBM＋CPU 128K/C16 | 64 | 14.43× | 94.1% |

SSD 的八个 rank 每波恢复均通过 SSD 证据验收。扩容两组的八个 rank 均实际读取 CPU 缓存，Raw 重算 265,216 个历史 token，KVServe 历史重算为 0。 [运行与统计口径](STORE_TP8.md) · [可核对的实测摘要](results/TP8_STORE_20261201.json)

## 历史交付检查

见 [VALIDATION.json](VALIDATION.json)：公开组名映射、三入口计划、RAW桥与启动参数、算子库哈希、已保存544请求的结果回放、集群CPU物化与镜像归档校验。命名整理后没有重新跑整套GPU性能实验，不能把CPU检查写成新的硬件吞吐复测。

## 前期合并版发布检查

合并版通过 11 项回归、12 个单场景 CPU 启动计划和 10 个配对配置的挂载检查。README 汇总既有 GPU 实测，原始实测清单和证据随包保留。

## 验收限制

旧 TP2 和 Store 数据每配置只有一次四波运行。TP8 C40 有两次独立复跑，范围限于上述已验证拓扑和工作负载。性能检查不证明graph/eager输出等价、优化前后输出等价或答案准确性。KVServe保留模型与框架优化，比较衡量整套方案。API窗口含软件开销，不是纯SSD或IB硬件时间。

结果入口：[完整结果与口径](results/README.md)、[公开对比表](results/COMPARISON.csv)、[原始结果](results/measured_RESULTS.json)、[原始证据归档](results/measured_evidence_20261129.tar.gz)、[实测源码清单](results/MEASURED_SOURCE_MANIFEST_20261129.json)。
