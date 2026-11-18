# 环境安装

项目名为 uflow，Python 包仍为 `juice`。依赖范围在 [pyproject.toml](../pyproject.toml)，
硬件镜像与提交环境在 [H20](../deployment/H20/README.md)、[5090](../deployment/5090/README.md) 维护。
已有可用 Docker 环境可直接使用，不因更新源码重新安装 CUDA。

## 开发环境

以下安装用于新环境；共享服务器变更依赖前先确认。

```bash
conda env create -f deployment/H20/environment.yml
conda activate juice
python -m pip install -e '.[train,eval]'
python -m pip check
```

`train` 包含 LMDB 和 TensorBoard；Piper FK 需要 `piper-eef`，仿真通信需要 `simulation`。
这些 extra 不等于已经具备机器人资产、URDF 或仿真环境。
H20 的 environment 文件不是 5090 的兼容保证，5090 使用对应部署环境。

## 模型和输出

| 设置 | 用途 |
|---|---|
| `JUICE_T5_DIR` | 已有只读 T5 编码器目录 |
| `JUICE_SIGLIP2_DIR` | 已有只读 SigLIP2 编码器目录 |
| 图像 decoder / 文本 head | 生成与评测时使用的匹配独立权重 |
| `HF_HUB_OFFLINE=1` | 模型齐全后避免运行时联网 |

数据从 bucket 只读，转换准备写 JFS；集群训练产物写平台输出盘，TensorBoard 使用 `/job_tboard`。
源码包不携带模型、数据、环境缓存或旧输出软链接。
训练节点不临时在线补装依赖；依赖、平台挂载及模型文件应在启动前准备齐全。

## 最小检查

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

版本与导入通过后，仍需实际 GPU/BF16、训练、验证及 TensorBoard 检查。
多节点另验 NCCL；仿真另验机器人资产。Python 3.11 二进制扩展不能直接挂入 Python 3.10 镜像。
后续使用见 [训练](train.md)，回归命令见 [tests/README.md](../tests/README.md)。

## 集群镜像

H20 构建来源为 [Dockerfile.h20](../deployment/H20/Dockerfile.h20) 与 [约束文件](../deployment/H20/constraints-h20.txt)；
5090 使用对应平台运行环境。构建和发布流程在部署目录维护，不在此复制镜像版本表。
修改 Dockerfile 不等于发布镜像，发布后还需检查实际依赖与平台挂载。
