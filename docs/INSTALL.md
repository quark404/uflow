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

**选用平台 DLP 仓库的 CUDA 12.8 / Torch 2.8 基础镜像，在构建阶段装齐依赖；提交模板已切换到发布镜像，训练启动时只检查，不在线安装。** 本地和网页共用独立的 `training_submit/H20/Dockerfile.h20`；其中关键包版本与 `constraints-h20.txt` 的一致性由回归测试校验。源码、模型、训练数据和凭据不打入镜像。

已发布标签为 `docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1`，镜像身份如下。**该产物不含 TensorBoard；当前 Dockerfile 已补充依赖，须另发新标签，不能把旧验收当作新镜像验收。** 平台不接受该镜像的 `@sha256` 引用，实际提交使用标签并归档 digest；不要覆盖旧标签：

```text
docker.hobot.cc/imagesys/yaoting.huang-test@sha256:c61d8aa590819c01fd3e8a16daab65989e234229721c2cddbaa07af3d20181c3
```

旧产物已通过非 root 导入与两卡 BF16 / AdamW / NCCL 小模块检查；这不是当前源码、完整模型或多节点验收。证据位于 JFS 训练根目录的 `cluster_mixed_h20_d04_image_20261030_225821/submission/`。实际训练状态只在[训练数据台账](../data/TRAINING_DATASETS.md)维护。

### 基础镜像与依赖

已拉取标签：`docker.hobot.cc/dlp/base:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma`。实际构建固定到以下 digest，防止标签变化：

```text
docker.hobot.cc/dlp/base@sha256:21161a0ba965cef62659a28298427d51dbbf36d71506486289fe1abb28771d2c
```

| 组件 | 构建后的运行环境 |
|---|---|
| Python / Torch / torchvision | 3.10.12 / 2.8.0+cu128 / 0.23.0+cu128，保留底座版本 |
| CUDA / NCCL | 12.8 / 2.27.3 |
| Transformers / WebDataset / LMDB | 5.13.1 / 0.2.111 / 2.3.0 |
| TensorBoard | 当前Dockerfile固定2.21.0，尚待发布新镜像 |
| 其他依赖 | 以 `training_submit/H20/constraints-h20.txt` 为准，含 Python 3.10 的 `tomli` 和下载工具的 `requests` |

底座的 NCCL **包元数据为 2.27.7，但 Torch 实际加载 2.27.3，且明确依赖 2.27.3**。构建时显式安装该版本统一两者，不按镜像标签猜版本，也不替换 Torch/torchvision。训练运行时发现版本不匹配直接退出。

Dockerfile 的依赖安装统一使用以下内网 pip 源，保留原有固定版本；网页构建节点需要能访问这两个地址：

```text
-i https://art-internal.hobot.cc/artifactory/api/pypi/pypi/simple
--extra-index-url https://art-internal.hobot.cc/artifactory/api/pypi/pytorch-virtual/simple
```

### 本地构建

在仓库根目录执行；只传 Dockerfile，不需要任何构建上下文或文件上传：

```bash
BASE=docker.hobot.cc/dlp/base@sha256:21161a0ba965cef62659a28298427d51dbbf36d71506486289fe1abb28771d2c
IMAGE=uflow:h20-runtime-local
docker pull "$BASE"
docker build --network host \
  --build-arg HTTP_PROXY="${http_proxy:-}" --build-arg HTTPS_PROXY="${https_proxy:-}" \
  --build-arg NO_PROXY=localhost,127.0.0.1,.hobot.cc \
  -t "$IMAGE" - < training_submit/H20/Dockerfile.h20
```

构建网络需要能下载 Python 依赖。代理仅从当前终端传给构建过程，不把开发机代理地址、登录 token 或 Docker 登录文件写进镜像。

### 网页端构建

网页的“添加构建指令”填写 **Dockerfile 指令**，不是 Shell 脚本或 `docker build` 命令；以仓库当前 [Dockerfile.h20](../training_submit/H20/Dockerfile.h20) 为唯一来源，不复制历史构建快照。

1. 选择上述 DLP 基础镜像并核对 digest，保留页面生成的 `FROM` 与维护者 `LABEL`。
2. 依次添加 `FROM` 后的一条 `ENV`、两条 `RUN`；反斜杠续行属于同一条指令。若弹窗单独选择类型，内容框只填关键字后的内容。
3. 使用唯一新标签；网页已有 `docker.hobot.cc/imagesys/` 前缀时不要重复填写。

三条指令依次完成路径设置、底座检查与固定依赖安装、非 root 导入检查。**不含 `COPY`，不用上传源码、填写 token 或复制 bucket 数据。** 网页构建节点须能访问内网 pip 源；不要照搬开发机代理地址。

仓库修改不会更新网页或已发布镜像。网页发布后拉取实际产物重新验收，归档 digest，再更新私有提交配置；维护者标签和间接依赖可能使本地与网页产物 digest 不同。

### 验收与发布边界

在新构建或拉取的镜像上执行运行时检查；`IMAGE` 应指向本次待验收标签：

```bash
docker run --rm --network none --entrypoint env --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/uflow:ro" "$IMAGE" \
  -u PYTHONPATH -u PYTHONUSERBASE JUICE_CLUSTER_IO_CONFIRMED=1 WORKING_PATH=/workspace/uflow \
  python /workspace/uflow/training_submit/H20/install_runtime.py --check-only
```

- **环境**：非 root 导入、固定版本、真实编码器与 BF16 / fused AdamW / NCCL 检查；仅 import 成功不代表可训练。
- **可视化**：确认镜像可写 TensorBoard 事件，再在集群核对 `/job_tboard` 挂载与网页曲线；说明见[训练手册](TRAIN.md#tensorboard-可视化)。
- **训练**：获准后做完整模型短测，记录数据范围、显存和耗时；小模型或单轨迹结果不替代全量、多节点验收。
- **存储**：bucket 只读，开发机输出写 JFS；不得修改权限或复制模型绕过访问问题。实际服务身份、挂载与输出持久化需在集群另验。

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

具体集群环境、模型路径和输入挂载由 [提交配置](../training_submit/H20/README.md) 维护，不在此重复一份路径清单。输入 bucket 只读；开发机输出与缓存用 JFS，当前 H20 集群用独立可写的 `/job_data/uflow`，不要求挂载 JFS。

## CPU 回归与调试

```bash
CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -t .
```

功能训练入口见 [训练手册](TRAIN.md)。开发机只做短时 debug；不因为环境检查通过就启动长训。可选评测依赖使用 `.[eval]`，真实评测还需要对应模型 readout/decoder 与数据，接口说明不等于评测已经完成。
