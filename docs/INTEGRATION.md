# KVServe 接入架构

Store 对照用各自脚本的 `--tp 4` 或 `--tp 8` 启用，旧 `--compare` 也可用。P/D 对照入口见 [P/D 启动方式](../README.md#启动方式)。公开入口位于 `benchmarks/`，测试组是 `raw`、`kvserve`。`compare.py` 生成匹配计划，`arm` 在 CLI、调度、计划和结果中统一使用 `raw` 或 `kvserve`。`engine.py` 和 `common/runtime.py` 根据该组名及 codec 配置物化独立工作目录。RAW 分派到独立启动器，不经过 KVServe 启动分支。

## 两条对照路径

- RAW：固定旧镜像的原生计算和传输，保留枚举的混合状态／SDK正确性桥、原生AITER后端选择和测量记录。详情见 [RAW基线](RAW_BASELINE.md)。
- KVServe：12层主KV FP8 E5M2 → 固定MixHQ高档3级／低档2级 → LC编码；QSA INT4，36层GDN INT4，PLE精确携带。当前 selected153 路径无Hadamard；级数不能写成bit数。

P/D 的 Mooncake Connector 适配位于 `kvserve/adapters/pd/`，使用 bulk256 提交和已验证的前缀帧复用，按协议恢复完整主KV、QSA、GDN及PLE。Prefill缓存命中与Decode缓存禁用分别验证，不能把前缀复用解释成省略向Decode传输。TP8 的 KV head 映射、四 HCA 绑定和 GDN 卷积恢复约束见 [TP8 P/D](PD_TP8.md)。

SSD 和 CPU offload 适配位于 `kvserve/adapters/store/`。SSD 通过本节点 Mooncake 逻辑 L3 路径恢复；正式每波验证disk-only GET和容器块读取。CPU 路径使用 rank 本地有界页锁定内存池，正式计时保持自然 LRU。公共启动命令按计划的 ssd 或 cpu tier 选择后端，CPU 场景直接启动模型和 CPU 缓存。

完整PLE兼容与消费前就绪等待由 `benchmarks/common/retained/apply_lc_ple.py` 物化到私有 overlay。收批辅助同处 `retained/`：SSD及HBM8窗口100ms，HBM16沿用回退后的窗口0。它们只作用于KVServe分支，不改变RAW。

`kvserve/FILE_MAP.json` 映射原始适配文件和库；新增正确性／收批辅助在准备阶段按显式代码应用。每次保存 `BUILD_RECEIPT.json`、`LC_PLE_COMPAT.json`、`LC_BURST_COMPAT.json`，检查实际加载来源。

Store TP8 使用同一个 selected153 主 KV／QSA 和 GDN130 路径。每个 rank 的主 KV 仍为一个 256 维 FP8 head，GDN recurrent／conv 改用实际分片尺寸。SSD 使用八个独立 owner，四个 HCA 两卡一组。见 [TP8 Store 测试与验收](STORE_TP8.md)。

镜像 ID 固定为 `sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5`。源代码快照在 `sglang/python/`，KVServe框架／模型／graph适配在 `sglang/overlays/`；RAW的P/D桥在 `sglang/raw_compat/`，Store桥在 `kvserve/adapters/raw_store/`。

端到端结果见 [results](results/README.md)，源码与现役库见 [ACTIVE_PATHS](ACTIVE_PATHS.md)。目录整理和公开命名调整不改变算子二进制、模型参数、压缩格式或计时方法。
