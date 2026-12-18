# GPUStack 四卡升级指南 · 1017 → 1214

适用于单机四张 RTX PRO 6000 Blackwell 96 GB、GPUStack 2.2.3 自定义 SGLang 后端、RAM Engram。包版本为 **1.2.0**。保留旧镜像、旧后端、旧部署以及完整 1017 模型目录，验收后再决定保留期限。

**仅升级权重时，原有张量接口兼容。需要修复 SM120 预填充时，使用本包生成新镜像。** 不需要重新拉取 SGLang 基础镜像、重装依赖或重启 Docker。只有切换同一组 GPU 时需要停止 1017，切换期间会中断推理。先准备镜像和模型，再安排停机。

## 1. 在 1017 所在 Docker Worker 制作新镜像

需要 Linux x86_64、Python 3.10+、可操作同一 Docker daemon 的账号，以及以下任一旧镜像。通过 GPUStack 运行的旧容器不需要停止。

- `dsv41-1017-sm120:20261020`，原半手动包
- `dsv41-1017-gpustack-cn:1.0.0`，原 Git 版

在 ZIP 所在目录执行。若同目录有配套的外层校验文件，先用 `sha256sum -c dsv41-1214-offline-1.2.0.zip.sha256` 验证。解压到全新目录。

```bash
set -e
python3 -m zipfile -e dsv41-1214-offline-1.2.0.zip .
cd dsv41-1214-offline-1.2.0
sha256sum -c SHA256SUMS.txt
python3 scripts/offline_upgrade.py
docker image inspect dsv41-1214-sm120:1.2.0 --format '{{.Id}} {{index .Config.Labels "deployment.sm120.prefill"}}'
```

预期最后输出新镜像 ID 和修复版本 `1b1353f97b76d032bc1f00fb6759afd646d32ffe`。如旧镜像改过名，可执行 `python3 scripts/offline_upgrade.py --base 本地镜像名或ID`。`--check-only` 仅校验镜像。重复执行会核对并复用合格的新镜像，目标标签冲突时停止。

脚本按镜像 ID 创建独立临时容器，不挂载模型或线上容器的目录。核对旧版代码哈希和动态库后，复制修复模块、启动器、文件清单并更新默认环境。候选镜像通过入口、代码、环境与动态库检查后才打新标签。探测容器和临时容器均禁用拉取与网络。依据 [docker cp](https://docs.docker.com/reference/cli/docker/container/cp/) 和 [docker commit](https://docs.docker.com/reference/cli/docker/container/commit/) 的本地镜像操作实现。脚本不读 GPUStack 密钥，不调用管理 API。

### 目标机没有可复用的镜像

本 ZIP 是**离线增量包**，不含 SGLang/CUDA 镜像层或模型权重。在有旧镜像的另一台 Linux x86_64 机器上执行上面的升级命令。若没有任何兼容旧镜像，在联网并具备四卡部署构建条件的 Linux 主机上解包并执行 `python3 scripts/deploy.py build`。然后导出新镜像。

```bash
docker save -o dsv41-1214-sm120-1.2.0.tar dsv41-1214-sm120:1.2.0
sha256sum dsv41-1214-sm120-1.2.0.tar > dsv41-1214-sm120-1.2.0.tar.sha256
```

将两个文件拷到目标机。确认目标标签未被其他镜像占用，在已解压的包目录中执行以下命令，示例假定 tar 与校验文件放在该目录。

```bash
sha256sum -c dsv41-1214-sm120-1.2.0.tar.sha256
docker load -i dsv41-1214-sm120-1.2.0.tar
python3 scripts/offline_upgrade.py --check-only
```

## 2. 准备独立的 1214 模型目录

官方 [ModelScope 模型](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) 有 48 个权重分片，约 510.3 GB。建议额外预留至少 700 GB，另计镜像导出和传输空间。不要覆盖 1017 目录或混用旧索引、旧模板、旧 Engram 表。

**Worker 可以访问 ModelScope** 时，可在 GPUStack 预下载完整 `deepseek-ai/DeepSeek-V4.1-Flash-1214`，文件筛选留空。如果版本不支持独立预下载，可先在联网机按下一段准备本地目录。

**Worker 完全离线** 时，在联网 Linux 机器使用包内下载器，下载后将整个目录原样转运到目标机的本地 NVMe。下载器使用独立虚拟环境，需要联网安装下载依赖。确认目录内文件真实可读，无指向外部缓存的失效链接。

```bash
bash download-model.sh /srv/models/DeepSeek-V4.1-Flash-1214
```

在目标机从包目录执行校验。`MODEL_DIR` 要指向实际含 `config.json` 的目录。完整校验会顺序读完约 510 GB，建议在切换前、磁盘负载较低时执行。

```bash
MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
python3 launch.py --model-path "$MODEL_DIR" --verify-files --full-hash
```

应显示 `1214 FILE CHECK PASSED: all 53 SHA256`。不带 `--full-hash` 时只校验五个元数据文件的哈希、分片集合及大小、两层 Engram 头，无法识别所有同尺寸旧分片。容器每次启动自动做快速检查。ZIP 内另附 `WEIGHTS-1214.sha256`，适合在模型目录运行 `sha256sum -c /绝对路径/WEIGHTS-1214.sha256`。

## 3. 新建 GPUStack 后端，再切换四张卡

1. 在推理后端管理里新建**独立自定义后端**，导入 `gpustack/backend.yaml`。镜像拉取策略使用允许本地复用的 `IfNotPresent` 或平台可用的仅本地策略。确认 Worker 和上一步使用同一 Docker daemon。
2. 记录原服务的四张 GPU、模型名和路由，暂停新请求，等待进行中的请求结束。通过 GPUStack 停止旧模型或将其副本数调为 0。确认显存释放，勿删除部署。
3. 按下表新建模型。若走本地路径，Worker 和推理容器必须能访问该目录。GPUStack Worker 自身为容器时，确认主机模型目录以相同绝对路径挂入 Worker。[GPUStack 本地模型部署文档](https://docs.gpustack.ai/latest/user-guide/model-deployment-management/#deploying-a-local-path-model)
4. 在**模型部署页面的环境变量区域**复制 `gpustack/model.env` 全部内容，然后启动新实例。不要把环境变量放进 Backend Parameters。`gpustack/model.json` 是联网 API 示例，包含示例 Worker 名，不要用于离线本地路径部署。

| 项目 | 设置 |
| --- | --- |
| 模型来源 | 本地路径指向 1214 目录，或选择 ModelScope 完整 1214 仓库 |
| 模型与 API 名称 | `deepseek-v4.1-flash-1214` |
| 后端 | `deepseek-v4.1-flash-1214-custom` |
| 后端版本 | `1.2.0-custom` |
| 镜像 | `dsv41-1214-sm120:1.2.0` |
| 副本与设备 | 单副本，手工选择原四张卡，关闭跨 Worker 分布式 |
| CPU Offloading | 开启 |
| Backend Parameters、独立 draft model | 均留空 |
| 基础参数 | TP4、EP4、RAM Engram、DSPARK block 5、524288 上下文、并发 8、共享池上限 4200000 |

不要把修复镜像挂到原 1017 模型上。新版启动器会拒绝 1017 索引。原仓库名及受管对象标记中的 `1017` 保留用于管理兼容，与实际加载的 1214 路径无关。

## 4. 验收与回滚

等待实例 Running 和预热完成。启动器日志应含 `"checkpoint": "1214"`、`"sm120_prefill": "1b1353f9"`、`"mode": "ram"` 和 1214 模型路径。确认有 `Exact ram Engram` 第 1、14 层及 `context_len=524288`、`max_running_requests=8`。共享池可能按页对齐。

```bash
docker ps --format 'table {{.ID}}\t{{.Image}}\t{{.Names}}'
python3 scripts/check_api.py
```

按提示输入 GPUStack 的 `/v1` 地址、模型名和推理 Key。脚本只发合成推理请求，检查短输入、超过 64 tokens 的输入、较长输入、短 JSON、并行工具调用及两条模拟结果回填。检查失败先排查路由、实际镜像、模板与日志。若使用视觉功能，另测真实图片与含图片的工具结果。按业务再测长文档、8 并发和超时，确认无乱码、错误结果或连接异常后再切换客户端模型名或业务路由。

**回滚**时先停止新流量并等待请求结束，将 1214 副本数调为 0，确认四卡释放。恢复原 1017 部署到 1 副本，等预热完成并复核原 API 名称和业务路由。无需回写模型、覆盖镜像或重启 Docker。

## 5. 升级依据与验证范围

- 2026-12-18 对照 [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main) 和 [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main) 官方仓库的配置、索引及共 96 个分片头。96,085 个张量名称、类型、形状一致。256 个视觉张量改变了分片位置，48 个权重哈希全部不同，Engram 仍在分片 47、48。参考 [SGLang 1214 说明](https://github.com/sgl-project/sglang/pull/58108)。
- [GPUStack 官方](https://gpustack.ai/blog/deepseek-v4-1-flash-1214-h100/) 在 8×H100、vLLM 上复用旧后端。[ZStack](https://www.zstack.io/brand-news/news/product-news/7115.html) 在四卡 RTX PRO 6000、SGLang、主机内存卸载上验证了 128K。两者均不能证明本包已在 512K 和并发 8 下达到特定性能。
- [FlashInfer #5095](https://github.com/flashinfer-ai/flashinfer/issues/5095) 记录了 SM120 稀疏预填充时越界索引引起的错误输出。采用[上游 PR #4](https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000/pull/4) 的固定提交 `1b1353f9`，将两路超过有效长度的索引在页转换前设为 -1。原 Engram 实现和 SGLang 基础层保持不变。
- 1214 的[参考编码实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/README.md) 更新了控制符边界。沿用旧 SGLang 内置解析器，未移植完整新版编码器。另有[非思考短输入异常报告](https://github.com/sgl-project/sglang/issues/58440)，与上述 SM120 问题分开验收，未采用实验性专家屏蔽。
- 离线验证覆盖源码哈希、CPU 张量掩码、模拟 Docker 流程和合成请求。未在本次开发环境实际构建、启动目标 Docker 容器或进行 CUDA、真实权重推理和吞吐压测。
