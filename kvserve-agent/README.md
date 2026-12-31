# KVServe-Agent · Step5 KV 压缩搜索

在 **4.5× 到 5.845×** 的压缩范围内，让 Agent 自动寻找端到端任务分数相对 Raw 下降不超过 **3%** 的配方。默认只跑 **HotpotQA**。交给同事执行时，直接发送 [Agent 任务说明](HANDOFF.md) 和本页链接。

## 快速开始

本目录使用 PyTorch 参考编解码器做真实打包和 KV 回写，尚未融合为 HIP 库。没有随包附带达标结果。

在已分配的单节点 8 卡 DCU 环境中，进入仓库的 `kvserve-agent/` 目录。需要已能运行 Step-5-Preview 的厂商 vLLM 环境，具体要求见下文。**只准备选中的数据集**。下面的路径和版本都要替换为本地实际值。

```bash
cd kvserve-agent
export STEP5_MODEL="/path/to/step5-checkpoint"
export STEP5_REVISION="immutable-checkpoint-revision"
export STEP5_DATA="/path/to/datasets"
export STEP5_OUT="/path/to/private-runs/hotpotqa-01"

bash run.sh all
```

`all` 会执行 CPU 自测、环境预检、八卡编解码探针、真实模型冒烟、搜索、留出评测与逐题复核。一次运行只加载一次模型。长任务在集群持久作业内执行。完成后查看 `$STEP5_OUT/REPORT.md`，并用 `bash run.sh verify` 独立复核。搜索没达标时退出码为 3，仍须复核。

## 只改一个参数切换任务

每次换任务请用新输出目录。下表各行是独立选项，任务名不区分大小写。

| 执行命令 | 需要的数据 | 评分 |
|---|---|---|
| `bash run.sh all` | `hotpotqa.jsonl` | HotpotQA 英文词级 F1 |
| `bash run.sh all --dataset HumanEval` | `HumanEval.jsonl.gz` 或 `humaneval.jsonl` | 带固定 Python 上下文的单次测试通过率 pass@1 |
| `bash run.sh all --dataset openmrcr` | `openmrcr.jsonl` | 精确前缀匹配后计算正文字符相似度 |
| `bash run.sh all --dataset hotpotqa,openmrcr` | 两个对应文件 | 两项分别验收，任一超线即失败 |

例如换成代码题，保留模型和数据目录设置后执行以下命令。HumanEval 还需要下文的本地隔离容器。

```bash
export STEP5_OUT="/path/to/private-runs/humaneval-01"
bash run.sh all --dataset humaneval
```

也可以设置 `STEP5_DATASET`，命令行 `--dataset` 优先。联合搜索时，首项提供 4 个开发集文本切片，所有选中任务均参与开发集选优与留出验收。复核从输出目录读取冻结的任务列表，不再传数据集参数。

## 输入格式

支持 UTF-8 JSONL 及 JSONL.gz，每行一道题。每个选中任务只保留一种文件名。默认每项需要 **42 条**有效输入，按文件顺序取够后固定种子划分为 6 条开发题和 36 条留出题。使用前固定好数据来源和顺序。聊天模板渲染后必须有 4,608 至 30,720 个 token，短样本和重复输入会跳过。样本不足时会提示实际可用数。下面的短行只演示字段。

**HotpotQA** 使用 LongBench 风格的多文档上下文、问题和参考答案。对多个答案取最高归一化词级 F1。仓库中的 P/D 性能样本格式不同，请勿直接用作精度评测。

```json
{"context":"多篇文档拼接后的英文原文…","input":"Which city …?","answers":["London"]}
```

**HumanEval** 使用原题的 `task_id`、`prompt`、`entry_point` 和 `test`。也接受文件名 `HumanEval.jsonl` 或 `humaneval.jsonl.gz`。模型只看到任务标识、固定代码上下文和题面。测试与参考解均不放入输入。

```json
{"task_id":"example/0","prompt":"def plus_one(x):\n    \"\"\"Add one.\"\"\"\n","entry_point":"plus_one","test":"def check(candidate):\n    assert candidate(1) == 2"}
```

原题通常达不到 4,608 token 的输入下限。为评测 KV 复用，程序从随包 Python 源码取固定 4,608 token 作为参考上下文，题面放在其后，第二次请求保留最后 1 至 64 个 token。Raw 和压缩组使用相同输入，每题贪心生成一次并实际运行单元测试。报告标为 **HumanEval + Python context**，不能与原版短提示排行榜直接比较。

代码评分需要本机可用的 Podman 或 Docker 和预载的 `python:3.12-slim` 镜像。可选 `STEP5_RUNTIME=podman` 或 `docker`，以及 `STEP5_PYTHON_IMAGE` 指定本地镜像。使用本地默认连接，容器里应有 Python 3 标准库。程序记录镜像 ID，禁止自动拉取，先做一正一负两个测试。每条生成使用独立的非 root 容器，关闭网络，根目录只读，不挂载宿主目录，限制 CPU、内存与进程数。只在获准执行生成代码的隔离环境里运行。计算镜像内没有容器运行权限时，请先准备具备权限的专用环境。**不会回退到宿主环境直接运行生成代码。** 语法错误、断言失败或超过 5 秒记零分，容器自身故障则阻断评测。复核需同一运行时和镜像。

**OpenMRCR** 的 prompt 可以是消息数组或其 JSON 字符串。也接受 `gold` 和 `prefix` 字段。

```json
{"prompt":[{"role":"user","content":"…"}],"answer":"CODE…","random_string_to_prepend":"CODE"}
```

## 运行环境

- 在已分配的 Linux 单节点环境中执行。参考组合是 Python 3.12、HIP PyTorch 2.11、厂商 vLLM 0.28.1 与匹配的 vllm_hcu 扩展、Transformers 和 Bash。使用已验证能加载 Step-5-Preview 的厂商环境。请勿用通用 PyPI 版本覆盖厂商栈。离线测试仅需 Python 3.10+ 和带 E4M3FN 的 PyTorch，建议 2.8 或以上。
- 服务使用 PP2 × TP4、每阶段 46 层、64 token 页、FP8、32,768 上下文和 eager 前缀缓存。需要正好 8 张可见、空闲且能容纳模型和 KV 的 DCU。参考节点每卡 64 GiB。按调度器指定设备可见性、通信环境和宿主网络。代码不修改设备列表。多节点切分、标准 CUDA vLLM 及 128K 不在此版本支持范围。
- 需要插件提供 `vllm_hcu.v1.step5_execution.execute_model`、`step4_dsa._INDEXERS` 和编译好的 `hcu_ops`。如需厂商 Python 覆盖层，可设置 `STEP5_PLUGIN` 指向包含 `vllm_hcu/` 的根目录。扩展必须与当前镜像兼容。只读挂载模型和数据即可，临时盘需有编译缓存空间，持久输出盘至少保留 2 GiB。服务只监听回环地址，默认使用自动分配的端口。请使用隔离作业环境，不要对外开放开发服务。
- 脚本不下载或安装模型、数据和插件。输入权重为本地完整 Safetensors 检查点，含配置、分词器与对话模板。输入模型版本填不可变的检查点版本号。程序记录配置哈希和分片文件清单，不对数百 GB 权重逐字节求哈希。

## 分步运行与恢复

首次迁移可分步排障。将下例的 `hotpotqa` 换为所需任务，所有阶段保持相同参数。只做离线测试时单独执行第一行即可。

```bash
bash run.sh selftest
export STEP5_DATASET=hotpotqa
bash run.sh check
bash run.sh smoke
bash run.sh run
bash run.sh verify
```

| 命令 | 通过条件 |
|---|---|
| selftest | 合成张量、模拟服务回执、评分器固定样例、故障注入与恢复测试通过 |
| check | READY，查看 plan.json、contract.json 与 device.log |
| smoke | SMOKE_OK，确认每个任务的 Raw 回答正常，压缩样例包含 8 个 rank 的字节回执 |
| run | PASS 或 NO_MATCH，自动复核后输出报告和配方 |
| verify | Verified PASS 或 Verified NO_MATCH，按题重算并核对字节、命中与冻结记录 |

分步模式下 smoke 和 run 分别加载服务。自定义模型代码须先审核，再给各阶段传 `--trust-model-code`。端口冲突可传 `--port`，需同时空出该端口与加 50 后的端口。默认显存比例 `STEP5_MEMORY_UTILIZATION=0.90`。用 `--dev`、`--per-task` 设置每项开发和留出题数，最低分别为 4 和 12。正式比较建议扩大样本，尤其是通过率这类离散指标。其余选项见 `bash run.sh --help`。

## 搜索和验收

1. 用开发集构造 4 个续写切片和 4 个合成口令检索切片。检查 Raw 自漂移、编解码是否生效、缓存命中和每个 rank 的包长。每个样例先清空专用服务缓存，再预填前缀、回写并复用，最多允许最后一页重算。
2. 从可行空间选 12 个起点，再围绕优胜者扩展 6 个候选。先比较 3 个切片，前 6 名补足 8 个。Top-128 加尾部概率桶的 KL **只用于排序**，启发式损失为平均 KL 加 0.5 倍检索 KL 加 0.1 倍最大 KL。
3. 前 3 名做开发集生成，按最差任务的相对降幅选出一名，冻结配方后才开始配对留出评测。默认每项任务 36 对 Raw 与候选生成。每项分别计算 `1 - 候选均分 / Raw 均分`，必须都不超过 3%。例如 Raw 为 0.80 时至少需要 0.776。报告同时给出百分点差。
4. [默认配置](policy.json) 要求 Raw 均分至少 0.30，异常输出不超过 10%。空答、截断和残留思考标签整题记零。Raw 不合格时暂停验收。小样本过线只说明本次样本达标，不能证明总体无损。

## 压缩比口径与算子入口

[搜索空间](space.py) 决定四类主 KV 的精度分配、头顺序、V 统计轴、幅度和 DSA 位宽。[编解码](hook/kvs_wire.py) 实际形成 16 字节包头、FP16 均值和跨度、位平面或三进制载荷，每五个三值符号占一字节。[回写逻辑](hook/hook_impl.py) 从包中恢复并散写到原 FP8 页。每个 rank 都需交出分项记录。

- 每层四个 head 以 1 位为基础，配方中四个主 KV 数字是额外精度配额。binary 依序分配额外位，ternary 将入选的二值头升级为三值头。报头模式 0 代表三进制，1 至 4 表示相应位宽。DSA 使用 2 至 4 位。头优先级可来自随包的 4K 掩码或按层轮换。
- 分子只计 69 个滑窗层的末 9 页、23 个全局层的有效页及每头的 DSA。分母统计实际编码张量的字节数，包含包头、量化参数和填充。逐样本核对无尾部与为每头每个 DSA 层保留 7,168 个未压缩 BF16 尾部字节两种口径，两者均须在目标内。4K 含预留时原始总量是 218,468,352 字节。
- 固定尾部是保守预算，未实际传输。测试不包含 transport framing、RDMA 或持久存储，不等价于线速、显存节省或公开版原生库性能。扩展算子时同步修改预算、实际编码、解码和分卡验证，使用新输出目录。

## 结果与排障

| 状态 | 退出码 | 处理 |
|---|---:|---|
| PASS | 0 | 样本判据通过。复核 REPORT.md、recipe.json 和 result.json |
| NO_MATCH | 3 | 流程完成，冻结候选未达标。保留失败项、配方和 leaderboard.json |
| BLOCKED | 2 | 评测无效或环境故障。看 progress.json、failure.log、device.log 和 server.log |
| RUNNING | 无 | 若调度器显示作业已被杀，视为中断。检查原服务已退出后再恢复 |

同一目录有排他锁，每题完成后原子写入 `cases/`。中断后使用原参数重复 all 或 run，先重做 Raw 自检再复用完整记录。无自动无限重试。更换模型、插件、源码、数据、评分、长度预算或策略必须新建输出目录。遇到已完成目录只复核原结果。OOM 先核对独占、可用显存和模型规格。缺回执时看服务日志中的 hook 导入、层布局和 rank 数。Raw 分数过低先看直接回答、数据字段、输出截断及模板。服务参数不匹配时对照目标厂商环境更新 serve.sh 并重新冒烟。核验程序报错应视为证据不完整。

输出含题目 ID、模型输出、参考答案、日志和环境信息，仅在授权环境保存。公开分享时只复制本代码包。分发包不包含模型、数据集、厂商插件或实验结果。
