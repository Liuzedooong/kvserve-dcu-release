# P/D 完整输入测试与 FP8 算子接入

测试入口固定为交付目录的 `benchmarks/run.py`。运行时会按照 `kvserve/FILE_MAP.json`，校验 `MANIFEST.json` 后把交付代码复制到独立工作目录；不使用私人实验目录的代码运行模型。

## 输入参数

```bash
python3 /public/share/rogon_admin/KVServe_DCU_Release/benchmarks/run.py pd \
  --length 65536 --output 8 --requests 8 --concurrency 8 --rounds 3 \
  --arm kvserve --pd-codec fp8-v127 \
  --cards 0,1 --prefill-numa 0,3 \
  --decode-cards 0,1 --decode-numa 0,3 \
  --graph decode --job-id YOUR_JOB_ID \
  --tag YOUR_UNIQUE_TAG --workdir /public/home/YOUR_USER/YOUR_NEW_RUN_DIRECTORY \
  --execute
```

- `--length` 是每条请求完整输入的 token 数。例如 32768、65536、98304。会用同一批 HotpotQA 内容重复/裁剪到精确长度，并保存输入指纹。
- 普通 P/D 不启用两端前缀缓存。它不是“历史缓存命中后只计算 500 token”的存储场景，也不是共享前缀合并预设。
- 上下文容量默认按输入与输出余量计算，可用 `--pd-context-length` 显式指定；会检查模型配置声明的最大容量，不会静默裁短。
- 长输入默认 `--pd-chunk-size 8192`，每块仍然实际参与计算；`--pd-max-prefill-tokens` 单独控制批次预算。传输分帧大小与输入长度相互独立。
- 最新 packet127 格式暂要求完整 256-token 分组。非整组尾块和前缀场景要显式选择 `--pd-codec release`；入口会拒绝不支持的组合，不会丢掉尾部。
- 当前干净 RAW 的验收范围为共享前缀预设，入口为 `benchmarks/pd/run.sh --compare --group raw`。下文完整输入的历史 RAW 数据保留当时的配置。
- 当前默认为非投机 Decode breakable graph 开启、Prefill graph 关闭。`--graph both` 是显式实验覆盖，不能当作默认设置。
- 本文的完整输入入口默认双机各 TP2。`benchmarks/pd/run.sh --tp 8` 会切换到单独的 [32K/C40 共享前缀 TP8 预设](PD_TP8.md)，不沿用本文的全输入负载。

## 已接入的优化与边界

主 KV：原生 FP8 E5M2 → 分页读取、K/V 量化及 LC 融合算子 → v127 共享 K 统计信息的数据包 → Mooncake RDMA → LC 解码与 FP8 分页写回。覆盖全部 12 个主注意力层；不做 Hadamard。

QSA：12 层 BF16 索引页 → group128 INT4 → 与主 KV 放入同一数据包 → 还原并写回。P/D 不再额外重复发送这些索引页；QSA 环形状态和位置状态仍按原协议传输。

GDN：将 v130 的向量读写、小组归约、固定图提交、固定映射描述符用到 P/D FP32 recurrent state。维度随 TP2/TP4 实际 shape 计算，保留原来的 INT4 FP32 scale 和请求标识头。P/D 的卷积状态与 PLE 等辅助状态仍走原有传输协议；不可把微基准中“全部 GDN/conv”的压缩率直接套到此处。

数据包桥接：只拼接实际有效字节；恢复端重新建立四页共享统计信息的布局，再调用原 v127 解码。保留 GPU 完成 fence、网络完成和恢复 ACK 后才能复用缓冲区。新增拼包/拆包时间属于 P/D 开销，必须计入端到端。

## 验证和指标

`docs/PD_PACKET127_VALIDATION.json` 记录两种独立 KV head、4/32/64 页的数据包桥接对比，以及 GDN TP2/TP4 形状验证。优化前后恢复的主 KV、QSA、GDN 张量逐字节一致；陈旧 GDN 请求标识被拒绝。此结论不是模型答案正确率结论。

正式结果以每次工作目录内的 `PLAN.json`、客户端逐请求记录、两端日志、`RUN_EXIT.json` 和验收结果为准。客户端记录 TTFT、TPOT、完整墙钟输入/输出吞吐以及两端响应元信息。模型 CPU forward 调用区间不视为纯 GPU 时间。Graph 的实际使用、缓存是否命中、压缩/传输/恢复字节和时间需要分别审计。

输入参数已做 4K/32K/64K/96K/128K 的静态配置检查；这不表示上述全部长度已完成模型性能测试。微基准的 GB/s 不等于模型端到端 token/s。
