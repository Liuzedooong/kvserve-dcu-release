# 32K、48K、64K 同批 P/D 历史对照

Qwen3.8 SlimQuant W4A8，SGLang，TP2 × 两节点。Raw 和 LC 两组都用 FP8 E5M2 attention KV。每波 20 条同批，每条补算 128 token，输出 1 token，无前缀提前发送。Prefill/Decode Graph 在这组历史数据中均关闭。各档 8 对计时波次，首 token 合计 480/480 一致。

| 总输入 | TTFT P50 Raw → LC | 整批吞吐 req/s Raw → LC | 数据 GB/批 Raw → LC，含线性状态 | 总压缩比 | Attention KV 压缩比 |
|---|---:|---:|---:|---:|---:|
| 32K | 1.395 → 1.110 s（−20.4%） | 10.55 → 14.98 | 11.38 → 1.99 | 5.71× | 5.35× |
| 48K | 1.899 → 1.540 s（−18.9%） | 7.64 → 10.31 | 15.91 → 2.81 | 5.66× | 5.35× |
| 64K | 2.425 → 2.012 s（−17.0%） | 5.99 → 7.87 | 20.44 → 3.63 | 5.63× | 5.35× |

总压缩比用实际发送负载。Attention 压缩比用双 rank 的 FP8 页原始字节和压缩帧字节。以上数据来自 2026-11-26 的历史同批复测。正式版 Decode Graph 开启，发布验收结果独立记录。

逐波数据 [32K](pd_coalesced_32k_reference.json) · [48K/64K](pd_coalesced_long_reference.json)。
