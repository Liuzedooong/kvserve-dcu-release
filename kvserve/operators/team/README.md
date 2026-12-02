# KVServe DCU：vLLM 0.28.1 + Mooncake Connector / Store + 可组合压缩算子

基于 `current/source.git` 最新 `main`。**请克隆 Git，不要使用 2026-11-17 的旧 INT4 tar 包作为当前代码**。本样例保留 vLLM 原生 P/D/Store 的 key、页生命周期与调度；KVServe 独立负责可配置的 GPU 编码/解码。当前 HCU gfx936/Qwen3-8B/TP1 的四个固定 profile：

| Profile | KVServe 压缩算法 | 相对原始 BF16 wire |
|---|---|---:|
| `int4-g128` | 融合 HIP INT4 | 3.76× |
| `int8-g128` | 分组 INT8（GPU 参考） | 1.94× |
| `mixhq4-bitpack4` | P0 MixHQ → P1 BitPack4 | 约 3.97× |
| `hadamard-mixhq4-bitpack4` | **P0 Hadamard → P0 MixHQ → P1 BitPack4** | 约 3.97× |

`src/kvserve_v1/compression/runtime/dcu/profiles.py`、`mixhq_pipeline.py` 和 `native_operators.py` 提供与 Mooncake 无关的固定算子工厂及编码/恢复事件接口。`operators/p0_hip/`、`operators/p1/` 保留真实 HIP kernel 源码，由 `operators/build_runtime.py` 在 HCU 运行镜像中编译。未知 profile 或 wire 不兼容会明确失败；不包含在线动态选择器。

## 当前仅有两个实验场景

| 场景 | 原始 BF16 基线 | KVServe 压缩 | 关键不变量 |
|---|---|---|---|
| **一：同节点 SSD KV 拉取** | 相同 KV 活动预算，原始页写入/读取本节点 NVMe | 压缩后写入 NVMe，回访 `O_DIRECT` 读回较少字节，GPU 恢复 | SSD 实际物理读写、命中、重算和 TTFT 同时对账；SSD 索引 LRU |
| **二：固定 HBM 扩容** | vLLM BF16 KV 预算 24 GiB | 12 GiB 活动 BF16 + 剩余预算内的 compressed resident KV + runtime/metadata | **全体 KV 物理预算 24 GiB、LRU 唯一淘汰策略；不启用旧 GPU L2 或拒写** |

**SSD 路径细节**：`store_base/local_ssd/ssd_backend.py` 真正访问 `/dev/nvme0n1p1` 所在的 `/data/docker` Docker named volume，通过 Linux `O_DIRECT` 与 4 KiB 对齐实现 `pwritev/preadv`，不调用旧 host-memory owner。本样例仍使用 `MooncakeStoreConnector` 的 hash-key、调度与恢复接口，**但不是 Mooncake 原生 SPDK/NVMe-oF SSD replica**。实验前检查设备，结束清理任务拥有的测试卷。

**HBM 路径细节**：`store_base/hbm_capacity/unified_store.py` 在同一 24 GiB KV 预算内计算活动 BF16、compressed slots、工作缓冲和管理预留，保存访问顺序并 LRU 驱逐最旧的非 leased 页。所有驻留页都在同张 HCU 的 HBM，**没有独立 GPU L2 层**。如果临时全部有合法请求租约，则显式报错而非伪装成功，不存在满池拒写选项。

## 执行（SCNet 登录节点）

```bash
# 首次克隆仓库后，复用已有 Slurm 作业的 f14r2n18 / 物理 HCU4
srun --jobid=983290 -N1 -n1 -c4 --overlap --exact -w f14r2n18 \
  bash "$PWD/vllm028/prepare.sh" </dev/null

# 快速验证：每组 8 预热 + 8 测量请求。此结果不是正式性能加速比
srun --jobid=983290 -N1 -n1 -c16 --overlap --exact -w f14r2n18 \
  bash "$PWD/store/run.sh" arm ssd-int4 smoke-ssd-01 8 --smoke </dev/null
srun --jobid=983290 -N1 -n1 -c16 --overlap --exact -w f14r2n18 \
  bash "$PWD/store/run.sh" arm hbm-int4 smoke-hbm-01 8 --smoke </dev/null

# 正式配对回放：raw、融合 INT4、Hadamard+MixHQ+BitPack4，逐臂冷启动
srun --jobid=983290 -N1 -n1 -c16 --overlap --exact -w f14r2n18 \
  bash "$PWD/store/run.sh" benchmark ssd ssd-study-01 8 </dev/null
bash store/run.sh compare ssd ssd-study-01
srun --jobid=983290 -N1 -n1 -c16 --overlap --exact -w f14r2n18 \
  bash "$PWD/store/run.sh" benchmark hbm hbm-study-01 8 </dev/null
bash store/run.sh compare hbm hbm-study-01

# P/D Connector 的组合 codec 单独端到端验证（node18/19 HCU5）
bash tests/run_pd_smoke.sh mixhq4 pd-mixhq-01
```

`store_base/run.sh` 当前只允许 `benchmark {ssd|hbm|all}`、`arm {ssd-*|hbm-*}`、`compare {ssd|hbm|all}`。`store_base/runner/run_concurrent.sh` 已停用并拒绝执行；旧 Store 内存 owner、GPU L2 和拒写数据仅保留为历史附录。`store_base/workload/compare_scenarios.py` 对齐请求和 trace，检查 SSD O_DIRECT、HBM 预算/策略、真实恢复与重算。完整数据与已知限制见 `交接.md`。

## 已验证与边界

- P0/P1 HIP 原生算子构建完成，覆盖 HCU 两种分页 stride 的 **8 项 GPU 组合测试通过**。
- Hadamard→MixHQ→BitPack4 的真实 Mooncake P/D 与历史内存 Store 均已验证；**SSD INT4 单臂**完成真实 NVMe 物理读写（2,235 次有效读取，5.60 GB），只是功能烟测，不能宣称 SSD 加速比。
- 新场景二的 LRU 代码 3 项单元测试通过，**实际 HBM 单臂烟测也通过**（3,088 PUT、3,023 GET 命中、0 拒写、结束 0 残留租约）。24 GiB KV 预算内计费 25,768,690,688 B，见 `evidence/hbm-int4-budget-lru-smoke-20261118.json`。
- **场景一 SSD raw/INT4 配对已完成**：在本机 NVMe 上，8 并发、32 测量，BF16→INT4 P50 TTFT **10.200→2.783s**、吞吐 **0.407→1.024 req/s**、O_DIRECT 实际物理读取 **62.29→15.86 GB**（3.93× 减少）；历史前缀重算均为 986 tokens，但恢复 token 不完全相等；完整输出 **22/32** 一致。见 `evidence/ssd-nvme-odirect-paired-20261118.json`。
- **三级 HIP 组合也已通过新 SSD 场景的短回放**：Hadamard＋MixHQ＋BitPack4 的实际 `O_DIRECT` 读取 4.64 GB（1,950 次）、写入 7.35 GB；见 `evidence/ssd-hadamard-mixhq-bitpack-smoke-20261118.json`。尚无相同 profile 的 BF16 配对性能结果。
- **同一三级算子组合还通过 HBM 24 GiB LRU 功能烟测**：8/8 测量完成，5,345 个压缩槽，3,023 GET 命中，0 拒写，0 残留租约。见 `evidence/hbm-hadamard-mixhq-bitpack-smoke-20261118.json`；这不是与 INT4 同条件的性能比较。
- **P/D 原生组合传输验收**：双节点 Mooncake TCP 3/3 请求成功、39 页压缩发送/恢复，输出前四个 token 完全一致 1/3，详见 `evidence/pd-hadamard-mixhq-bitpack-20261118.json`。
- **场景二真实配对已完成**：8 并发、32 测量，BF16→INT4 P50 TTFT **5.732→1.908s**、吞吐 **0.667→2.156 req/s**，历史前缀重算 **434,650→986 tokens**；但只 **19/32** 完整生成序列与 BF16 一致，详见 `evidence/hbm-24gib-lru-paired-20261118.json`。这属于新单预算 HBM-LRU，不是旧 GPU L2 数字。
- **16 并发 HBM LRU 压力结果**：7,138 次真实 LRU 驱逐、0 拒写，然而该轮短回放 GET 命中 0、cached tokens 0，表现出缓存抖动，不应将 8 并发收益推广到高压场景。参见 `evidence/hbm-lru-16-concurrency-pressure-20261118.json`。
- 只验证 Qwen3-8B BF16 FullAttention/TP1/gfx936；Qwen3.8 混合注意力、linear state、其他硬件页布局及完整任务质量另行验证。

## 历史 INT4 专项交付记录（保留）

旧版 `KVServeMooncakeConnector` 接 P/D，`store_adapter.py` 接 Store。两者各自管理页生命周期、传输和缓冲区，把页号或经过校验的页地址交给 `kvserve_v1.compression.runtime.dcu.PagedRuntime`。历史 runtime 调用同一套 GPU 融合 INT4 算子，编码返回完成事件、payload 地址和长度，解码直接写回 BF16 KV 页。P/D 沿用 Mooncake 的握手、发送与确认，等写回完成才向调度器报告。Store 沿用 key、批量 PUT/GET 和缺块处理。

## 代码增量

**以下是 2026-11-17 固定 INT4 旧版的代码增量，不能当作新增多算子样例的行数。** 按物理行计数，基线为实测镜像中的原始 HCU Mooncake connector 及上一版 Store 交接源码。生成补丁的脚本和生成结果是同一逻辑的两种表示。

| 位置 | 变化 |
|---|---|
| 容器内独立 `kvserve_mooncake_connector.py` | 原版 2,542 行，生成版 2,652 行。文本 diff `+155/-45`，忽略纯缩进后 `+110/-0`。 |
| `vllm028/pd.py` | 新增 75 行，负责格式握手校验、压缩缓冲注册、发送和恢复。 |
| `store/mooncake_adapter/store_adapter.py` | `+26/-73`，净减 47 行。启动器另有一行 `PYTHONPATH` 替换。 |
| `vllm028/patch_connector.py`、`patch_store.py` | 分别 159、53 行，供构建时生成上述接入代码。 |
| `src/kvserve_v1/compression/runtime/dcu/` | 共用接口 123 行。底下的分页编码、分页恢复、原生提交及构建脚本共 560 行，复用原 INT4 实现。 |
| `vllm028/hcu_compat/` | 沿用 3 个旧版 HCU 插件兼容文件，共 443 行。通过挂载加载，含针对 `TransferTopology` 的运行时兼容钩子。 |

上游 `vllm/` 核心源码的文件变更为 **0**。模型、attention、scheduler、KV cache manager 文件均原样使用。P/D 通过外部 connector 入口启用，HCU 兼容钩子只在测试进程内加载。

## 算子与选择

| 路径 | 源码入口 | 适用范围 |
|---|---|---|
| 融合 INT4（runtime profile=`int4-g128`） | `src/kvserve_v1/compression/runtime/dcu/` | 本次两端测使用。BF16 页直接编码到 INT4，读回时融合反量化和分页写回。gfx936、Qwen3-8B 的 36 层全注意力固定页，TP1，64 token/页。 |
| 分组 INT8（runtime profile=`int8-g128`） | `src/kvserve_v1/compression/runtime/dcu/int8_runtime.py` | 同页布局、分组 INT8，GPU 完成事件；目前是正确性样例，未做 HIP 融合或性能归因。 |
| MixHQ＋LC D128 | `operators/mixhq_lc_d128/` | 同事实测完整 16 MiB 往返 65.41 GB/s，包含联合 K/V 前端、LC 编解码及融合恢复。对应 `evidence/mixhq-lc-d128.json` 的 `ingress-scan-broadcast-tail`。 |
| MixHQ＋LC D256 | `operators/mixhq_lc_d256/` | 同事实测真实 Qwen3.8 BF16 子集，16 MiB、8 层、1 本地 KV head，九轮 67.29 GB/s。包含 V 页基址优化、LC 编码、融合恢复和原生提交。对应 `evidence/mixhq-lc-d256.json`。 |
| P1 独立算子 | `operators/p1/` | 当前独立入口为 BitPack、BitUnpack 及 Cascaded 的已验收方向。DCT/Haar、码本和旧基础路径在备用档案中。 |

INT4 使用每 128 个 BF16 值 64 B 码流、4 B FP32 scale，固定页 payload 为原始字节数的 17/64。优先使用已验证版的融合编码和写回，Store 还使用 C 固定提交。P/D 编码用同一个 GPU kernel 的固定 HIP 计划，以页号直接提交。两个 MixHQ＋LC 版本的原生导出及实测快照作为独立算子放在同一包内，适用页几何和线上 wire 格式须分别绑定。历史 vLLM 端测只选择融合 INT4 profile；新版 `tests/run_pd_smoke.sh` 与 `store-int8` 单臂命令支持选择 INT8。

各算子的导出函数、入口和复用约束见[算子入口](算子入口.md)。

## 运行

基础版本是 SCNet 的 vLLM 0.28.1+das.77acaf6.dtk2604。P/D 延续 PR #61085 的 runtime/connector 职责划分，使用对旧版 HCU 源文件做 SHA-256 检查的挂载补丁。vLLM 主 PR 后续需单独接入该 profile。两种路径的 GPU/主机缓冲各自持有。

先把包解压到可写目录，从登录节点进入该目录。确认使用原有作业、实验端口和目标卡空闲。当前 Store 固定在 node18 的 HCU4，P/D 使用两节点的 HCU5。以下命令使用运行方自己的 tag。

```bash
srun --jobid=983290 -N1 -n1 -c1 -w f14r2n18 --overlap --exact \
  bash "$PWD/vllm028/prepare.sh" </dev/null

# Store int4 arm，脚本负责停止本次启动的 Store 服务
srun --jobid=983290 -N1 -n1 -c8 -w f14r2n18 --overlap --exact \
  bash "$PWD/store/run.sh" arm store-int4 test-store-01 8 </dev/null
python3 vllm028/check_store.py store test-store-01

# P/D 在两个终端分别启动，等待两个 /health
srun --jobid=983290 -N1 -n1 -c4 -w f14r2n18 --overlap --exact \
  bash "$PWD/vllm028/launch_pd.sh" prefill test-pd-01 int4 </dev/null
srun --jobid=983290 -N1 -n1 -c4 -w f14r2n19 --overlap --exact \
  bash "$PWD/vllm028/launch_pd.sh" decode test-pd-01 int4 </dev/null
python3 vllm028/check_pd.py http://f14r2n18:18660 http://f14r2n19:18661 \
  http://f14r2n18:19660 run/test-pd-01/results.json
```

保存两端 Docker 日志到 P/D 运行目录后，运行 `verify_pd_logs.py results.json prefill.log decode.log`，逐请求核对压缩发送与恢复。结束时只停止 `codex-kvsruntime-<tag>-prefill/decode` 这两个测试容器，保留 Slurm 作业。`prepare.sh` 会校验 `archive/20261117/` 中的 Store 交接包并在工作副本生成适配器。该包提供已有的 Store 和复测脚本，实际压缩从当前版本的 `src/` 加载。模型和镜像使用 SCNet 已有版本。

## 验证

以下旧表为此前**固定 INT4** 的实测结果，不是新 INT8 的性能报告。

两条路径在 gfx936 上使用 Qwen3-8B BF16、TP1 和同一融合 INT4 profile。压缩比按原始 KV 字节除以 payload 字节计算，含量化 scale。

| 端到端路径 | 验证结果 | 原始 KV → INT4 | 记录 |
|---|---|---:|---|
| 两节点 Mooncake P/D（TCP） | 3/3 请求答案关键词正确，逐请求核对发送和恢复页数，共 39 页。与同一 Decode 服务的本地 BF16 参考相比，2/3 请求的 4 个生成 token 全部相同。 | 351 MiB → 93.23 MiB，3.76× | [逐请求记录](evidence/pd.json) |
| vLLM + Mooncake Store（单节点独立 Store 进程，24 GiB GPU KV 池） | 实际 8 并发，32/32 请求完成。成功写入 3,227 个对象，733 个读批次恢复 5,802 页，GET miss 为零。TTFT p50 2.03 秒，1.66 请求/秒。 | 30.45 GB → 8.09 GB，3.76×（写入） | [验收指标](evidence/store.json) |

这次验证确认了实际传输、恢复和推理完成。P/D 的并发、多 rank、RDMA，以及 Qwen3.8 的 linear state 和 MixHQ＋LC 在线接入仍待验证。表中的压缩比为字节缩减，当前回放无同轮性能基线。
