# 给执行 Agent 的任务

请先阅读 [运行指南](README.md)。在已授权的独占单节点八卡 DCU 作业中搜索 Step5 KV 压缩配方，要求压缩比为 4.5× 至 5.845×，每个选中任务的端到端分数相对 Raw 下降不超过 3%。KL 只排优先级。默认执行 HotpotQA，若我指定了其他任务，按下表选择。

| 目标 | 在 `kvserve-agent/` 目录运行 |
|---|---|
| 默认 HotpotQA | `bash run.sh all --dataset hotpotqa` |
| HumanEval 代码任务 | `bash run.sh all --dataset humaneval` |
| OpenMRCR | `bash run.sh all --dataset openmrcr` |
| 联合验收示例 | `bash run.sh all --dataset hotpotqa,humaneval` |

1. 核实已分配作业、可见设备、显存、外部计算进程与磁盘。检查 `STEP5_MODEL`、`STEP5_REVISION`、`STEP5_DATA` 和 `STEP5_OUT`。只需选中的数据集。输出目录放在仓库外的私有持久存储中，每组实验独立。若有 SHA256SUMS，先执行 `sha256sum -c SHA256SUMS`。缺资源时说明缺项，不下载权重、抢占设备或停止他人进程。
2. HumanEval 使用固定 Python 上下文加原题，执行生成代码需获准使用本地隔离容器及预载的 Python 镜像。不要把测试或参考解拼进输入，也不要在宿主机上执行生成代码。确认预检里的正反样例和冒烟通过。不得自动换成其他数据集或静态相似度。
3. 在持久作业中执行上表选中的一条命令。记录作业编号、run.json 中的 run_id、监督进程 PID 与验收命令 `bash run.sh verify`。使用调度器的完成通知或作业监控。不得同时启动第二份服务。检查 plan.json 的选中任务、每项的 Raw 冒烟与压缩样例的 8 个 rank 字节记录。Raw 异常时排查模板、输出长度、任务格式与环境。
4. 退出码 0 和 3 都需要再执行 `bash run.sh verify`，核对状态一致。0 对应 PASS，3 对应 NO_MATCH。核验报错、被杀、BLOCKED 或仍在 RUNNING 都不能宣布完成。遇到 OOM、数值异常、回执缺失先排障。临时通信中断只在有日志依据且确认原服务退出后，使用原参数原目录恢复一次。不要清除历史结果。
5. 回报模型版本、任务与指标、每项样本数、Raw 和候选分数、相对降幅及百分点差、压缩比范围、实际搜索数、候选 ID、状态及复核结果。HumanEval 标注为带固定代码上下文的 pass@1。附 REPORT.md、recipe.json、result.json 与逐题记录所在位置。不要将原始题目、答案、环境信息、凭证或日志提交到公开仓库。
6. NO_MATCH 时说明失败项并保留最佳开发集配方。不得按留出结果反复换候选、换题或放宽门槛。后续扩大搜索时另用全新的留出集。
