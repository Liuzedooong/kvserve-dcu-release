# 当前实际调用的算子与适配

当前交付公开组名为 KVServe，内部使用 selected153 的无Hadamard路径。旧Hadamard实现与P0／P1替代策略保留为源码参考，不代表当前入口同时调用全部算子。

| 环节 | 当前源码／入口 | 运行库 |
|---|---|---|
| 主KV K量化及LC | `kvserve/operators/selected153/keycompare.hip` | `libmain153-keycompare.so` |
| 主KV V量化及LC | `kvserve/operators/selected153/vcompare.hip` | `libmain153-vcompare.so` |
| 主KV融合恢复 | `kvserve/operators/selected153/compact140.hip`；由 `storage_selected153.py` 选择 | `libmain140-compact3.so` |
| QSA INT4打包／恢复 | `kvserve/operators/selected153/qpack133.hip`、`storage_selected153.py` | `libtransfer133-qpack.so` |
| GDN INT4 | Store：`storage_gdn130.py`；P/D：`qwen_gdn130.py`、`kvserve/operators/pd/packet127/pd_gdn130.hip` | Store `libgdn130.so`；P/D `libpd-gdn130.so` |
| Store分组提交 | `kvserve/operators/lc67/storage_group153.hip` | `libstorage-group153.so` |
| P/D批量提交及前缀帧复用 | `kvserve/adapters/pd/lc-overlay/pd_bulk_encoder.py`、`pd_prefix_reuse.py`；源码 `kvserve/operators/pd/packet127/e2e-bulk/` | `libpd-bulk-control.so`、`libpd-bulk-packet.so`、`libpd-packet-copy-bulk.so` |
| PLE精确尾部与就绪等待 | `benchmarks/common/retained/lc_ple_codec.py`、`ple_wait_only.py` | Python兼容层，复用现有提交与恢复事件 |
| KVServe专属收批 | `benchmarks/common/retained/lc_ingress100.py` | SSD／HBM8为100ms，HBM16为0 |

Store库位于 `kvserve/native/store/`，P/D库位于 `kvserve/native/pd/packet127/`。两套 `storage_selected153.py` 分别在 `kvserve/adapters/store/` 和 `kvserve/adapters/pd/lc-overlay/`。精确文件映射以 [FILE_MAP.json](../kvserve/FILE_MAP.json) 为准；物化后来源／哈希以运行目录的 `BUILD_RECEIPT.json` 为准。

主KV覆盖12层，QSA覆盖12层，GDN覆盖36层；主KV高档3级／低档2级是量化级数，不是3bit／2bit。当前路径不运行正逆Hadamard、DCT、Haar等替代变换。

## FP8 算子吞吐实测

`selected153` 独立算子测试使用 12 层、6 份真实的 2048-token FP8 样本；每份 200 次迭代、每进程 3 轮、3 个进程，用同步墙钟计算中位吞吐。压缩、解压和往返都以一次输入的原始字节数为分子。

| 统计范围 | 压缩 GB/s | 解压 GB/s | 往返 GB/s |
|---|---:|---:|---:|
| FP8 主 KV＋QSA | 108.75 | 149.51 | 61.33 |
| FP8 主 KV＋QSA＋GDN | 199.29 | 250.29 | 109.46 |

同口径的配对记录中，聚合往返从 108.36 提升到 109.46 GB/s，主 KV＋QSA 往返从 60.47 提升到 61.33 GB/s。候选与其配对基准的码流和恢复结果一致。该测试在单卡测编解码，范围独立于 P/D、SSD、CPU offload 端到端测量。历史带 Hadamard 路径的 24.16 和 32.15 GB/s 对应另一份主 KV 样本和计时，跨版本倍率需以同样本复测为准。

记录见 [算子原始实测](../kvserve/operators/selected153/FORMAL_RESULT.json) 和 [旧版算子交接](FP8_CODEC_HANDOFF.md)。

## 构建边界

`kvserve/operators/selected153/` 保存选中K/V源码与环境记录；相关辅助源在 `kvserve/operators/lc67/`，P/D辅助构建脚本在 `kvserve/operators/pd/packet127/`。重编译应在固定旧镜像内输出到新的私有目录，再更新构建收据并做数值／路径验证；不能把未验证的新库覆盖为已测二进制。

`benchmarks/build_native.py` 是原Store基础库构建入口，不是“一键重现全部selected153”的保证。交付启动默认使用已验收且哈希固定的预编译库。P1独立算子在 `kvserve/operators/team/`，微基准GB/s不等于端到端输出token/s。

核心K/V、恢复与QSA的独立构建入口：`bash kvserve/operators/selected153/build.sh /新的绝对输出目录`。补齐的精确来源及现役二进制对应关系见 `SOURCE_PROVENANCE.json`。此次已在固定旧镜像、无GPU设备的环境中临时编译四个核心库成功；未替换发布库，临时产物未做GPU数值或性能验收。
