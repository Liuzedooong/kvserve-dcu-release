# 三场景性能与执行记录

2026-12-01 双机 TP8/C40 复测见 [TP8 摘要 JSON](TP8_PD_20261201.json) 与 [TP8 P/D 文档](../PD_TP8.md)。以下为历史 TP2 P/D 和 Store 记录。

结果字段 `arm` 使用 `raw` 或 `kvserve`。历史原始记录中的 `lc` 在展示汇总中映射为 `kvserve`；原始文件和数值保留。

- [COMPARISON.csv](COMPARISON.csv)、[RESULTS.json](RESULTS.json)：公开名称的展示汇总，含输入／输出吞吐、客户端TTFT、TPOT、读取／发送API时间、绝对节省与加速倍数。
- [measured_COMPARISON.csv](measured_COMPARISON.csv)、[measured_RESULTS.json](measured_RESULTS.json)：三脚本原始实测汇总，逐字保留。
- [measured_evidence_20261129.tar.gz](measured_evidence_20261129.tar.gz)：10组、544个正式请求的计划、客户端记录、资格检查、四rank事件与模型日志；不重复打包算子二进制。
- [MEASURED_SOURCE_MANIFEST_20261129.json](MEASURED_SOURCE_MANIFEST_20261129.json)：当时实测代码的完整哈希，独立于本次整理后的根目录MANIFEST。

性能使用完整墙钟，包含波间控制，历史建立及预热不计入四波。输入吞吐包含历史命中，新增token吞吐另列。P/D使用两节点各TP2，共享前缀且Decode缓存关闭；Store使用单节点TP4，64K历史＋500新增，8／16并发、输出16。P/D输出4，20并发，总输入64K，其中65408命中、128新增。

读取／发送时间是四波API活动窗口并集：P/D发送端两rank，Store四rank。API活动不等于纯SSD／IB硬件时间，HBM全命中时CPU读取为0、加速倍数留空。HBM8的收益不能解释成CPU拉取加速。缓存／graph执行检查不证明输出等价或任务准确性。

TP8 Store 配置与实测另见 [TP8 Store 测试与验收](../STORE_TP8.md)。

表中的结果来自整理前源码清单对应的真实GPU运行；本次公开名称迁移只做回放与启动准备验证。没有重写历史源码哈希或把CPU检查冒充新GPU实测。
