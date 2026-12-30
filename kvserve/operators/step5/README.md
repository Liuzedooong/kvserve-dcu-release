# Step5｜KVServe 单卡编解码算子

**接入先跑 `python3 -B tests/check.py`。** 默认入口为 `mxzd4c1.f0`，输入是 Step5 的 4,096 token KV 页，输出是 4 个 head 的恢复结果。预编译库、源码和测试都在这个目录里。复制整个 `step5/` 即可独立使用，原有 Qwen 入口保持不变。

| 这次要做什么 | 使用的文件 | 验证方法 |
|---|---|---|
| 先接单卡 4K 整包 | `python/step5_codec.py`、`native/libmxzd4c1.so` | `python3 -B tests/check.py` |
| 直接接入 C++／HIP | `include/step5_codec.h`、[描述符与缓存约定](ABI.md) | 先核对 64、80、448 字节三种结构 |
| 接 128K 的一个阶段、一个 head | `libpd360.so` 整段或 `libpdchunk.so` 分段 | `python3 -B tests/check_long.py` |
| 对 128K 历史片再做无损短码 | `python/short_codes.py`、`libsqueeze.so`、`liblc78.so` | 上一项同时验证 W27 和 h88 |
| 查原始计时和本次验证范围 | [验证记录](VALIDATION.md)、`tests/records.csv`、`tests/reference.json` | `python3 -B tests/check.py --cpu` |

## 1. 运行条件

在已分配一张空闲卡的海光 DCU 容器内执行。验证环境为 Linux x86-64、gfx936、DTK 26.10 系列镜像、Python 3.12、HIP 版 PyTorch 2.11.0 和 NumPy 2.1.0。镜像 ID 见 `MANIFEST.json`。需要容器正常挂载海光驱动，且允许锁页内存。先确认 `torch.cuda.is_available()` 为真。用同一进程、同一主机线程、同一张卡和同一条主流完成一次调用。

在本目录运行以下命令。自测使用固定种子生成数据，约束为 92 层、23 个 DSA 层和 4 个逻辑 head，无需模型权重、推理服务、网络或真实业务样本。

```bash
sha256sum -c --quiet SHA256SUMS
python3 -B tests/check.py
# 长上下文接入时再运行
python3 -B tests/check_long.py
```

只有 CPU 时可以先运行 `python3 -B tests/check.py --cpu`，它只检查参考算法、描述符边界与历史记录。设备调用需要另行验证。不要给测试脚本传 `python -O`。

## 2. 接入示例

在本目录启动 Python。实际接入时，把示例中的合成数据换成自己的 `Parts(layers, index, tail)`。外部推理框架只需把本目录的 `python/` 加到模块搜索路径。

```python
import sys
sys.path.insert(0, "python")
sys.path.insert(0, "tests")       # 仅用于生成样本
from step5_codec import Step5Codec, Parts
from check import synthetic, device_parts

encoder = Step5Codec()
decoder = Step5Codec()
src = device_parts(synthetic(), encoder.device)
packet = encoder.encode(src)
received = packet.clone()        # 模拟交付到独立接收缓冲区
heads = decoder.decode(received)
print(len(heads), heads[0].layers[0].shape, packet.nbytes())
```

| 数据 | 4K 发送端的连续张量形状 | 处理方式 |
|---|---|---|
| 滑窗主 KV，69 层 | 每层 `[9, 2, 64, 4, 192]` | FP8 → MixHQ 分头量化 → LC 位平面编码 |
| 全局主 KV，23 层 | 每层 `[64, 64, 4, 384]`，末维为 K、V 各 192 | 同上。按页恢复至 FP8 |
| DSA 辅助索引 | `[23, 64, 8, 256]` | FP8 分组 INT4，256 个值共享 1 个尺度 |
| BF16 尾部 | `[23, 3584]` BF16 或 `[23, 7168]` 字节 | T11 无损编码，逐字节恢复 |

- 主 KV 按层号 0–91 排序，层号除以 4 余 3 的层使用全局布局。索引和尾部只按这 23 层的顺序排列。传入有限的 `torch.float8_e4m3fn` 或等价的 `torch.uint8` 字节，地址至少 16 字节对齐。所有页按逻辑顺序给出。原生非连续物理页可按 [ABI.md](ABI.md) 构造页表。
- 4K 输出为 4 份 `Parts`，每份主 KV 的 head 维为 1，辅助索引和尾部各有一份。恢复结果均为 `uint8` 原始字节，可用 `.view(torch.float8_e4m3fn)` 或 `.view(torch.bfloat16)` 解释。主 KV 和 DSA 有量化损失。T11 无损。
- `Packet` 的 `main/index/tail` 分别有 8、2、2 个有效视图。只复制有效区，不传底层存储容量。需要长期保存时先 `clone()`。同一端使用相同版本、掩码和形状。只接收可信来源的数据，外部传输还需校验长度和完整性。
- Python 入口侧重接入正确性，会检查形状和报头并同步完成。原生异步提交、工作区、错误字和测量边界见 [ABI.md](ABI.md)。使用其他模型、其他 token 数或不同分页时，需要重新适配。

## 3. 按需重编

原目录可只读挂载。把输出写到独立目录，不覆盖 `native/`。核心算子仅依赖 DTK 编译工具，短码扩展还需 g++ 和 Python 3.12 开发头文件。

```bash
out=$(mktemp -d)
bash build.sh "$out"                # 4K、128K 整段和分段
bash build_short.sh "$out"          # 长历史无损短码
python3 -B tests/check.py --lib-dir "$out"
python3 -B tests/check_long.py --lib-dir "$out"
```

核心编译参数固定在 `kernels/defines.txt`。编译脚本映射设备诊断字符串中的源码前缀，不需要原工程目录。可用 `HIPCC` 指定 hipcc 可执行文件。LC 依赖和许可说明保留在 `kernels/lc/`。

## 4. 测量边界

4K 历史实测为压缩 **699.86 GB/s**、解压写回 **743.29 GB/s**、往返 **360.27 GB/s**，按四个目标 head 的逻辑数据量计，压缩比 **5.845×**。这组数值只描述单卡算子。长上下文的分片、短码和服务层重复引用单独计量。交付包不启动模型、调度器、RDMA 或存储服务，也不改其他模型已有路径。
