# 固定的旧版 SGLang 镜像

镜像：HYGON SGLang 0.5.18，DTK26041，Python3.10，sf_b075。

镜像 ID：`sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5`。

集群目录内复用原 Release 的实际归档 `sglang-0.5.18-dtk26041-sf_b075-461f8146292d.tar.gz`。相同文件系统下使用硬链接，原归档内容不变；完整校验值在 `SHA256SUMS`。

本地轻量代码压缩包只包含准备脚本、说明和校验值，不重复携带约12GB镜像。在可访问原 Release 的集群上执行：

```bash
bash images/prepare.sh
docker load --input images/sglang-0.5.18-dtk26041-sf_b075-461f8146292d.tar.gz
```

其他机器先取得同一份归档，执行 `bash images/prepare.sh /绝对路径/镜像归档.tar.gz`，脚本会校验它。不能用最新版 SGLang 替代该镜像。
