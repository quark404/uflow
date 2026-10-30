# 开发与容器环境

项目名为 **uflow**；Python 包、CLI 和 Conda 环境名暂保留 `juice`，避免破坏现有提交与 checkpoint 配置。已验证的环境配方在 [environment-h20.yml](../environment-h20.yml)，依赖范围在 [pyproject.toml](../pyproject.toml)。

## 已有环境

```bash
conda activate juice
python -m pip check
```

需要更新本地源码安装时，在仓库根目录执行 `python -m pip install -e '.[train,eval]'`；不要为了整理文档重建已有环境或升级训练依赖。

## 新机器

```bash
conda env create -f environment-h20.yml
conda activate juice
python -m pip check
```

该配方使用 Python 3.11、PyTorch 2.7.1 / CUDA 12.8 wheel、torchvision 0.22.1、transformers 5.13.1、webdataset 0.2.111、lmdb 2.3.0。它不是自动升级到最新版本的模板；新机器仍需检查 NVIDIA 驱动、GPU 可见性和 CUDA 运算，不能只以 import 成功判断 H20 可训练。

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA")'
```

这只是环境检查，不会证明完整模型的显存、分布式通信或数据挂载已通过。

### 5090 开发机

保留一份环境基线，不另建未经验证的 5090 镜像或依赖文件。`environment-h20.yml` 记录的是 H20 已测试组合，迁移时须在目标机器验证 PyTorch wheel 的 GPU 架构、驱动兼容性、真实 CUDA 运算与 NCCL，不能直接把 H20 的成功结果当作 5090 验收。完整骨干的 DDP 显存限制和通用预检命令见 [新机器训练](TRAIN.md#迁移到-5090-等新机器)。

同步仓库时保留源码、配置、测试和文档；不复制 Conda 环境、`__pycache__`、本机 `juice.egg-info`、`outputs` 软链接或运行产物。新机器重新安装 editable 包，并明确设置 `JUICE_T5_DIR`、`JUICE_SIGLIP2_DIR`、JFS 缓存和输出目录。测试/训练结果仍写 JFS，不写回源数据。

## 集群镜像

**选择：保留当前 robotlab-mani CUDA 底座，叠加固定的 uflow 运行依赖；不把“支持 H20”的裸镜像当作可直接训练的环境，也不直接替换平台通信栈。** 已有 32 卡任务使用冻结源码，本文的本地修改不会自动进入该任务。

本机实际检查到的版本，而非镜像标签推断：

| 组件 | 本地 `juice` | 原集群底座 | uflow 候选运行镜像 |
|---|---|---|---|
| Python | 3.11 | 3.10.12 | 保留 3.10.12 |
| Torch / torchvision | 2.7.1 / 0.22.1，cu128 | 2.8.0 / 0.23.0，cu128 | 保留底座版本 |
| Transformers | 5.13.1 | 4.57.1 | 5.13.1 |
| WebDataset | 0.2.111 | 未安装 | 0.2.111 |
| LMDB | 2.3.0 | 1.7.5 | 2.3.0 |

原底座实测能导入 Torch/torchvision 和训练模块，CUDA 架构列表包含 H20 对应的 `sm_90`；实际 NCCL 为 **2.27.3**，不能仅按标签里的 `nccl2277` 判断。原 8 卡 V/L 模板未安装项目依赖，4 卡使用未固定版本的 editable install，混训入口也只有宽松依赖范围；这些都不能视为一致、已验收的运行环境。现在三个 H20 模板统一使用固定 digest 与同一个安装/检查入口。

关键版本统一在 `training_submit/constraints-h20.txt`，不从本地 Conda 强行覆盖镜像中的 Torch/NCCL。安装前验证底座 CUDA 栈；版本不符直接失败，禁止 pip 静默替换。安装后检查全部关键版本及实际导入。

从仓库根目录构建：

```bash
tar -cf - pyproject.toml training_submit/Dockerfile.h20 \
  training_submit/install_runtime.py training_submit/constraints-h20.txt | \
  docker build -f training_submit/Dockerfile.h20 -t uflow:h20-runtime-20261030 -
```

基础镜像固定为：

```text
docker.hobot.cc/imagesys/robotlab-mani@sha256:441527719f3ef8a4be6aa0c452710a110b1f7a9f7a943daae77362e412b38146
```

**本地构建不等于集群可拉取。** 候选镜像尚未上传 registry；模板暂使用上述可拉取底座＋固定依赖安装。发布候选后，在新提交中使用其 registry digest，并将最后安装命令改为 `python training_submit/install_runtime.py --check-only`，避免训练节点在线安装；保留模板对上传源码及 `PYTHONPATH` 的设置。

**2026-10-30 容器实测通过**：真实 SigLIP2 / Flan-T5 编码、BF16 SDPA 前后向与 fused AdamW；另用双卡小型三模态模型验证 NCCL、DDP 梯度存储复用、梯度累积和两次更新。容器 CPU 回归 **431 通过、2 跳过**；本地 Conda 为 **432 通过、1 跳过**。镜像仅增加约 **111 MiB** 依赖层，复用约 32.7 GB 的底座；源码和数据不打入镜像。

两个跳过项是旧任务头训练与旧 VQA tokenizer 测试，它们依赖默认 Hugging Face 缓存，离线容器未带该缓存；通过显式只读模型目录的真实编码已另行验证。`pip check` 在原底座与候选中均只有 `pygobject` 缺 `pycairo` 的同一条图形界面依赖告警，没有新增告警；未为训练引入无关 GUI 依赖修复。

**权限检查不可省略**：本机直接以容器 root 读取只读 bucket 模型，实测 `config.json` 返回 `PermissionError`。本地测试应使用 `--user "$(id -u):$(id -g)"`；不要修改 bucket 权限或转存模型绕过。集群服务身份和挂载方式必须独立验证，不能直接套用开发机 UID。若临时把 Python 包装入 tmpfs，该目录必须允许加载动态库，`noexec` 会导致 `.so: failed to map segment`，这不是 H20 不支持。

验收分层：容器导入与真实编码器 → BF16/AdamW 短测 → 单节点 DDP → 四节点 NCCL、只读输入/JFS → 完整模型 100 步及恢复。前几层通过不保证最后两层；尤其本地 Conda 的 2.547 秒/步不能直接当作该镜像或 32 卡的结果。容器实测证据存于 JFS `uflow-training/repository_image_audit_20261030/`。

## 冻结模型与缓存

通过环境变量指定已存在的本地目录：

| 变量 | 用途 |
|---|---|
| `JUICE_T5_DIR` | Flan-T5-small tokenizer / encoder |
| `JUICE_SIGLIP2_DIR` | 当前视觉 encoder |
| `JUICE_SIGLIP2_DECODER_DIR` | SigLIP2 视觉生成 decoder，按任务需要使用 |
| `JUICE_DINO_DIR` / `JUICE_DINO_DECODER_DIR` | 可选 DINO 分支，不是当前主线 |
| `HF_HOME` | 可写 JFS Hugging Face 缓存，不指向只读模型源或 home |

模型目录在各节点都必须可读；不要依赖训练时临时联网下载。`HF_HUB_OFFLINE=1` 可用于本地资源齐全后的离线检查，`TOKENIZERS_PARALLELISM=false` 避免多进程 tokenizer 额外并行。

具体集群环境、模型路径和输入挂载由 [提交配置](../training_submit/README.md) 维护，不在此重复一份路径清单。输入 bucket 只读；输出与缓存必须是独立可写 JFS 路径。

## CPU 回归与调试

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -t .
```

功能训练入口见 [训练手册](TRAIN.md)。开发机只做短时 debug；不因为环境检查通过就启动长训。可选评测依赖使用 `.[eval]`，真实评测还需要对应模型 readout/decoder 与数据，接口说明不等于评测已经完成。
