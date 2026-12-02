# KVServe LC：整合包 P/D 跨节点实测

日期：2026-11-26。最终结果采用修复后的 r2，Prefill / Decode graph 均开启。

本轮完整计时输出吞吐 **29.5610 token/s**，输入吞吐 **15,135.23 token/s**。相对本轮 r1 双 graph 为 **+10.42%**。历史 2026-11-16 LC 为 29.2737 token/s（三轮吞吐中位数），r2 对应三轮中位数为 29.5500 token/s，历史参照变化 +0.94%。历史跨日期比较不是同日严格 A/B。

## 测试条件和实际路径

- 指定旧 HYGON SGLang：`0.5.18+dtk2604.torch2110.2610211227.g414c32`。
- 镜像：`sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5`。
- 模型：`Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp`；实际 `speculative_algorithm=None`，非推测 Decode。
- Prefill：`f14r2n18 HCU6,7`，TP2，NUMA6,5；Decode：`f14r2n19 HCU0,1`，TP2，NUMA0,3。两端通过 Mooncake、`ib0/shca_0` 通信。不是跨节点 TP4，也不是 SSD 恢复。
- 同一批 20 条 HotpotQA，精确输入 4096 token，并发20，每请求输出8 token、`ignore_eos=True`。先预热2波，每波20请求；再测3波，共60请求、480输出token、245760输入token。
- 输入来自 HotpotQA，按原基准分词及裁剪/重复上下文至精确4K；不是原始自然长度分布。输入指纹与历史完全一致：`47fd33f9b224188a62d76dfcd607e8df471907c53a00d310c84c21f3ad04bfd5`。
- 缓存关闭，Prefill 对每条请求计算完整4K，再压缩/发送 KV；这不是“缓存历史＋500新增token”的场景。Decode 接收并恢复 KV 后续写。
- LC 主KV适配、GDN INT4、QSA去重/量化和原生PLE等辅助状态共同构成当前P/D协议。本轮没有运行 RAW 或独立 INT4 基线。

```text
4K HotpotQA 请求
  ├─→ Prefill 节点 TP2：完整 Prefill → 主KV MixHQ＋LC / GDN INT4 / QSA辅助处理
  │                              ↓ Mooncake / IB 发送
  └─→ Decode 节点 TP2：预分配 → 接收并恢复KV与辅助状态 → Decode graph → 流式输出
```

## 三组同日测试

| 配置 | 输入 token/s | 输出 token/s | 平均 TTFT 秒 | TTFT P50 秒 | TTFT P95 秒 | 平均 TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| r1 双 graph，发现遗漏 | 13,707.03 | 26.7716 | 3.8953 | 4.5588 | 5.7279 | 36.429 |
| r1 仅 Decode graph，对照 | 13,565.77 | 26.4957 | 3.9346 | 4.6023 | 5.7954 | 35.748 |
| r2 修复后双 graph | 15,135.23 | 29.5610 | 3.5132 | 4.1074 | 5.1693 | 35.515 |

完整吞吐使用三波正式请求从最早提交至最后一条请求完成的墙钟，包含波间间隔，排除模型加载、graph捕获及预热。TTFT/TPOT来自客户端流式时间戳；TTFT是每条请求的提交到首token，TPOT为首token后每token平均间隔。不同请求并发，不能把请求时延相加作为墙钟。

r1仅Decode graph是显式关闭Prefill graph的诊断对照，不修改后续默认双graph要求。r1与该对照源码清单一致。r2修复的是模型映射，原生编解码二进制没有改变。

## r2 三轮原始成绩

| 正式波次 | 波次墙钟 秒 | 输入 token/s | 输出 token/s | TTFT P50 秒 | TPOT P50 ms |
|---|---:|---:|---:|---:|---:|
| 1 | 5.414558 | 15,129.58 | 29.5500 | 4.1169 | 35.566 |
| 2 | 5.414883 | 15,128.67 | 29.5482 | 4.1064 | 35.484 |
| 3 | 5.409553 | 15,143.58 | 29.5773 | 4.1091 | 35.673 |

完整三波窗口：16.237611秒，成功完成60/60请求。只有一次服务启动内的三轮结果，尚未做多次独立启动交叉重复，不能宣称跨日长期稳定。

## 发现并修复的整合遗漏

r1将P/D Prefill的模型文件映射到了Decode/Store公共模型。虽然语法、文件哈希、挂载和双graph命令均通过检查，Prefill特有的 `load_prefill_hc_mode()`、`hc_input_norm`、`hc_following`、`combine_for_next_mix` 和量化结束钩子丢失。

这不仅丢掉HC链式融合，还使原模式文件中GDN分块、GDN布局、QSA候选、激活INT8和SiLU配置没有按原入口加载。两组r1都偏慢，不能将历史回退直接归因于Prefill graph。

r2保留原Prefill模型主体的字节，只附加双graph兼容尾部；Decode和Store维持原公共模型。新增语义检查：Prefill映射必须不同于Decode，且主体必须与历史Prefill主体完全相同。运行日志已确认以下钩子生效：

```text
KV_GDN_PREFILL_TRIAL
KV_HC_RMS_ACTIVE adjacent_guard=1 enabled=1
KV_PREFILL_QSA_TOGGLE active=1
QWEN_GDN_LAYOUT plan=...
QWEN_PREFILL_ACTINT8 active=1
```

## 主要时间花在哪里

以下均为三轮中位数，单位ms。前三行是从每轮请求开始算的时间位置，不能相加；最后一行是RDMA调用区间并集，可与模型计算重叠，也不能直接从总墙钟扣除。

| 观察点 | r1 双graph | r1 仅Decode graph | r2 双graph |
|---|---:|---:|---:|
| 首笔传输排队（相对本轮开始） | 2262.974 | 2284.288 | 2039.658 |
| 最后一笔 Prefill KV 就绪（相对本轮开始） | 5682.298 | 5751.985 | 5127.744 |
| 最后一次 RDMA 完成（相对本轮开始） | 5698.172 | 5770.505 | 5144.116 |
| 最后传输至最后输出 | 272.933 | 265.622 | 266.547 |
| RDMA API 活动窗口并集 | 35.564 | 36.016 | 35.969 |

主机forward调用窗口并非纯GPU执行时间；Decode日志中的transfer等待也含等待Prefill和请求排队，不能直接当作IB传输耗时。仅开启graph不保证净收益，必须结合实际吞吐和上述就绪时间判断。

## 实际KV载荷及graph证据

按r2第二正式波次的发送端全部rank RDMA日志计数（每轮20请求、两rank）：

| 载荷组件 | 实际字节 | MiB |
|---|---:|---:|
| kvserve_frame | 207,295,772 | 197.693 |
| gdn_int4 | 345,058,560 | 329.073 |
| qwen_ple | 7,373,440 | 7.032 |
| qwen_qsa_ring | 495,360 | 0.472 |
| other | 64,000 | 0.061 |
| 合计 | 560,287,132 | 534.331 |

每波实际调用200次，两rank状态均成功，未归属请求的字节为0。本轮没有同条件RAW，不生成新的RAW读取加速倍数或新的三路压缩率。磁盘读取时间在P/D里不适用；RDMA API活动窗口不是纯IB硬件带宽。

Prefill端有Prefill graph实际使用日志；Decode端有Decode graph实际使用日志。捕获记录包含各rank的shape、分段数和eager边界；部分注意力/PLE操作仍在breakable graph的eager边界执行，不能称为所有GPU计算完全捕获。

历史29.27测试日志也已确认使用IB和Decode graph：Prefill的75条批次采样均为graph=False，Decode的15条采样均为graph=True。因此IB是既有路径，不把本轮成绩说成首次从TCP切到IB的收益。

## 输出和验证边界

输出长度及请求协议检查通过，未评测答案准确率。r2中同题三次输出发生变化的prompt有 **19/20**；不能据此宣称输出等价或准确率通过。graph/eager及重复输出一致性问题仍需单独处理。本报告保留真实性能记录，不将请求成功等同于答案正确。

67.29GB/s是固定快照编解码单测，单位和边界均不同；本次是包含Prefill、跨节点发送、恢复及Decode的模型输出吞吐。当前P/D保留自己的FP8协议，不能直接把BF16 Store单测的native函数替换进去。

## 溯源

- r1源码清单：`4f0d259675f21adfe7cd01163f84462ca9f93a01308876b19f95d87db6632a7f`。
- r2源码清单：`31444369d91c7501206509b8fda2109bd36facba6f76bc8892a81ce89b9cfb0c`。
- 原始远端工作目录：`/public/home/zedong_liu/scnet-workbench/kvserve-pd-unified-20261126/`。
- 本地各case的 `PLAN.json`、`RUN_EXIT.json`、`RESULT.json`、`DETAILED_RESULT.json`、客户端逐请求日志、两端服务日志、容器配置与graph捕获记录保留在同目录的各run子目录。
