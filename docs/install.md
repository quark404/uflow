# 环境安装与依赖规范

项目名为 `uflow`，核心 Python 包名仍为 `juice`。基础依赖范围定义于 [pyproject.toml](../pyproject.toml)，各平台硬件镜像与提交环境维护于 [H20](../deployment/H20/README.md) 与 [5090](../deployment/5090/README.md)。
已有可用 Docker 镜像可直接使用，**禁止**因源码更新重新安装 CUDA 或在训练节点上临时在线 `pip install`。

## 1. 本地开发环境（H20 示例）

在共享服务器变更或新建环境前需先确认授权（见 `.agent/instructions/cluster.md` §1）：

```bash
conda env create -f deployment/H20/environment/environment.yml
conda activate uflow-h20
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -e '.[train,eval]'
python -m pip check
```

- **可选依赖组（Extras）：**
  - `train`：包含 LMDB 与 TensorBoard 等训练核心依赖。
  - `piper-eef`：Piper 机械臂正运动学（FK）转换依赖。
  - `simulation`：仿真环境通信依赖（注：安装 Python 包不包含机器人模型资产或仿真器本体）。
- **平台与版本对齐：**
  - H20 需使用 `PyTorch 2.8.0+cu128`、`cuDNN 9.10.2`（`91002`）、`NCCL (2, 27, 3)`（禁用旧版 2.7 `juice` 环境）；每次激活 `uflow-h20` 后必须设置上述 `LD_LIBRARY_PATH`，防止系统路径优先加载旧版 cuDNN。
  - 5090 需使用 [deployment/5090/](../deployment/5090/README.md) 对应的独立部署环境，不可直接套用 H20 配置。
  - 严格匹配 Python 小版本（如 Python 3.11 编译的二进制扩展不可直接挂载至 Python 3.10 镜像）。

## 2. 预训练编码器与输出路径

| 环境变量 / 路径 | 用途与约束 |
| :--- | :--- |
| **`JUICE_T5_DIR`** | 指向本地或挂载的只读 Flan-T5 文本编码器目录 |
| **`JUICE_SIGLIP2_DIR`** | 指向本地或挂载的只读 SigLIP2 视觉编码器目录 |
| **`JUICE_SIGLIP2_DECODER_DIR` / Text Head** | 图像生成（VL2V/VA2V）与评测所需的匹配解码器及文本输出头权重 |
| **`HF_HUB_OFFLINE=1`** | 本地权重就绪后强制开启离线模式，避免训练或推理节点运行时联网 |

- **存储隔离纪律：** 生产数据从 `/horizon-bucket/` 只读挂载，转换产物写个人 JFS；集群训练输出写平台输出盘，TensorBoard 事件写 `/job_tboard`。打包源码快照时**严禁**携带模型权重、数据集、环境缓存或旧输出软链接。

## 3. 最小化环境验收

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.nccl.version(), torch.cuda.is_available())'
```

- **逐层验证边界：** 版本与导入检查通过后，仍需依次执行单机 GPU/BF16 短训（见 [训练手册](train.md)）、多机 NCCL 通信检查及仿真资产检查；回归测试命令见 [tests/README.md](../tests/README.md)。

## 4. 集群基础镜像维护

- **镜像构建来源：** H20 镜像由 [Dockerfile.h20](../deployment/H20/environment/Dockerfile.h20) 构建；[constraints-h20.txt](../deployment/H20/environment/constraints-h20.txt) 用于运行时依赖约束，5090 使用对应平台镜像。
- **发布验证：** 镜像构建与发布流程统一在各自 `deployment/` 目录下维护；修改 `Dockerfile` 后必须完成实际构建发布，并验证容器内库版本与平台路径挂载是否生效。