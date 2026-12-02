# 干净 RAW 的固定边界

沿用 2026-11-29 实测的当前 RAW，不使用 reuse_release 历史优化 RAW。统一入口与三个 run.sh 都明确分派到以下独立实现，旧 engine 的 RAW 直接入口已拒绝执行。

## P/D

`sglang/raw_compat/MANIFEST.json` 枚举正确性桥。加载旧镜像自己的模型、MoE、调度和 graph 实现，工厂 AITER 后端选择用于避免原生 LightOP 权重重排 OOM。只挂载六个传输／配置正确性文件：完整传递主 KV、QSA、GDN、PLE，使用原生传输并记录 API 窗口。没有 LC 批量编码、前缀帧复用、模型计算优化或者自定义调度覆盖。

## SSD 与 HBM＋CPU

`kvserve/adapters/raw_store/MANIFEST.json` 枚举四个正确性／SDK 文件。只挂载 registry、Mamba component、unified linker 三个桥；不挂载模型、scheduler、graph 性能文件。保留原生 QSA shadow 并计入预算。CPU 后端是每卡16GiB的有界 pinned LRU＋普通同步拷贝，不启用 LC 流水线。

SSD 使用镜像 MooncakeStore.batch_get_v2 原生完整对象 GET，SDK 的 disk-only session 接口不支持该对象；按现有256MiB响应缓冲容量分割 API 调用，避免原生 SDK 溢出。这是已验证的正确性容量限制，不是之前的优化 RAW 流水线。每波验证内存副本清除、disk-only GET和实际块读取。

Store Raw 由独立原生启动器运行。TP8 使用 8 个 rank 的 GDN 容量计算和 SSD owner/HCA 映射。SSD 负载沿用 64K 历史，扩容默认 128K/C16。Raw 与 KVServe 在每个配置内使用相同输入、并发和 TTFT 计时口径。Docker 和 SSD volume 用当前 Slurm 作业号打标。 [预设与验收](STORE_TP8.md)

## 固定的可比条件

每对 RAW／KVServe 匹配输入、并发、波数、graph开关、卡号和缓存预算。记录实际缓存命中／恢复／重算，以及 graph 使用。KVServe 保留现有框架和模型优化，故完整方案收益不能都归因于压缩本身。未完成资格检查不能发布吞吐结果。
