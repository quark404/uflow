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

当前成品标签为 `docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1`，已核验的镜像身份如下。平台本次对 `@sha256` 引用返回 image not exist，因此实际提交使用原始标签，并在提交前核对、归档 digest；不要覆盖正在使用的标签：

```text
docker.hobot.cc/imagesys/yaoting.huang-test@sha256:c61d8aa590819c01fd3e8a16daab65989e234229721c2cddbaa07af3d20181c3
```

该发布产物已拉取核验：非 root、取消路径变量时全部固定依赖检查通过；本地两张 H20 的 BF16、fused AdamW、DDP/NCCL 小模块三步通过。证据位于 JFS 训练根目录的 `cluster_mixed_h20_d04_image_20261030_225821/submission/`；这不是完整模型或四节点训练结果。当前提交从零连续训练，不设 100 步门槛，实际运行见[训练数据台账](../data/TRAINING_DATASETS.md)。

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
IMAGE=uflow:h20-web-20261030
docker pull "$BASE"
docker build --network host \
  --build-arg HTTP_PROXY="${http_proxy:-}" --build-arg HTTPS_PROXY="${https_proxy:-}" \
  --build-arg NO_PROXY=localhost,127.0.0.1,.hobot.cc \
  -t "$IMAGE" - < training_submit/H20/Dockerfile.h20
```

构建网络需要能下载 Python 依赖。代理仅从当前终端传给构建过程，不把开发机代理地址、登录 token 或 Docker 登录文件写进镜像。

### 网页端构建：按截图逐条填写

截图中的页面已生成 `FROM` 与维护者 `LABEL`，下面的“添加构建指令”应填写 **Dockerfile 指令**，不是 Shell 脚本，也不是 `docker build` 命令。

1. **先更换基础镜像**：截图当前选的是 `b300-cuda1302-torch291-py312-flattn283`，不是本次验证的环境。切换为上面的 `ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma`，并核对 digest。不要重复添加 `FROM`。
2. **维护者**：保留页面生成的 `LABEL maintainer=yaoting.huang-labs`。
3. **点击“添加构建指令”三次**：按顺序填写 [Dockerfile.h20](../training_submit/H20/Dockerfile.h20) 中 `FROM` 后面的 **一条 `ENV`、两条 `RUN`**。反斜杠续行属于同一条指令，不要拆成多个构建块。如果弹窗单独选择了 `ENV`/`RUN` 类型，内容框只填关键字后面的内容。
4. **新镜像名称**：本次发布标签为 `yaoting.huang-test:uflow-h20-20261030-1`；网页已有 `docker.hobot.cc/imagesys/` 前缀，不要重复填写。后续构建使用新标签并重新验收。

三条指令依次完成：持久化 Python 路径 → 检查底座并安装固定依赖 → 固化非 root 用户的包搜索路径并检查实际导入。**不含 `COPY`，不用上传文件、挂载源码、填写 Git token 或复制任何 bucket 数据。** 旧 `web-build.sh` 是 Shell 格式，不用于这个页面。

若已填过旧指令，只需在第一条 `RUN` 的 `python3 -m pip install` 中补上上述两个源参数，保留包列表。仓库修改不会自动更新网页，也不会改变已经运行中的构建。

本地按同一份 Dockerfile 构建，网页发布后仍须验证实际产物；维护者标签及重新解析的间接依赖可能使镜像 digest 不同。后续训练使用已验收发布标签，并归档对应 digest。

本次网页指令的本地构建与验证证据目录：

```bash
REPORT=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/development/outputs/container-validation/h20-web-instructions-20261030
```

目录中的 `Dockerfile.h20` 和 `web-instructions.txt` 是换源前的历史输入快照，不覆盖修改；新构建请使用仓库中的 Dockerfile。不要将开发机的代理地址照搬到网页。

### 本地验收与发布边界

**2026-10-30 本地镜像 `uflow:h20-web-20261030` 已通过以下验收，测试结束后已释放 GPU。该结果对应换源前的构建产物；内网源构建后的镜像仍需单独验证：**

| 检查 | 结果与范围 |
|---|---|
| 真实编码与 GPU 运算 | SigLIP2 / Flan-T5、BF16、fused AdamW 的真实训练前后向通过 |
| 完整模型四卡训练 | H20 0/2/3/4，hidden1792 / depth26，micro4 × accum4 × 4卡＝global64；NCCL/DDP、AdamW、双 EMA 连续完成 8 步，无 OOM，loss/梯度均有限 |
| 数据范围 | VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM 各 64 QA＋一条 ABC 轨迹；七种轨迹任务均有曝光，**不是全量数据验收** |
| 时间与显存 | 8 步平均 3.46 秒/步；第 3–8 步平均 2.58 秒/步；各 rank 最大 allocated 88.09 GiB / reserved 93.76 GiB。模型初始化约 146 秒，单列统计，不含初始化的步时不能代替集群预算 |
| CPU 回归 | 465 项：462 通过、3 跳过；跳过为两项依赖默认 HF 缓存的旧测试及一项未安装可选 `pyarrow` 的评测测试 |
| 构建格式与运行身份 | 依据截图整理的独立 Dockerfile 在零上传上下文下构建通过；非 root、取消路径变量的关键包检查通过。此表为发布前本地镜像结果，发布产物检查见本节开头 |

`pip check` 仍报告底座自带 `pygobject` 缺 `pycairo` 的 GUI 依赖问题；未为训练修补无关 GUI 包。原底座的 Torch/NCCL 版本冲突已消除。此短测验证运行链路，不证明 loss 收敛或全量吞吐；未生成大 checkpoint，保存/恢复留给发布后的验收。

本次证据均在上述 `REPORT` 目录，未复用旧 Shell 构建镜像的训练结果。运行包检查可独立复现；在仓库根目录执行，取消 shell 路径变量，以验证依赖真正保留在镜像中：

```bash
docker run --rm --entrypoint env --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/uflow:ro" uflow:h20-web-20261030 \
  -u PYTHONPATH -u PYTHONUSERBASE JUICE_CLUSTER_IO_CONFIRMED=1 WORKING_PATH=/workspace/uflow \
  python /workspace/uflow/training_submit/H20/install_runtime.py --check-only
```

完整训练测试使用主机 UID/GID 和必要的补充组，bucket 只读挂载，输出/缓存写 JFS。不要修改 bucket 权限或复制模型绕过权限问题；集群服务身份和实际挂载必须另验。

实际训练配置和逐步指标在 `$REPORT/image_smoke_4h20/`，汇总为 `validation-summary.json`，镜像 ID 为 `local-image-inspect.json`。再次运行前先确认四张卡空闲，不把短测当作长训启动器。

提交模板统一使用上述成品标签和 `python3 training_submit/H20/install_runtime.py --check-only`，不再使用旧 robotlab-mani 底座。实际任务状态只记在[训练数据台账](../data/TRAINING_DATASETS.md)；已有冻结源码不会随工作树修改。四节点通信/挂载、完整模型 100 步及恢复仍由集群任务验收，本地短测不能替代 32 卡长训验收。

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
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -t .
```

功能训练入口见 [训练手册](TRAIN.md)。开发机只做短时 debug；不因为环境检查通过就启动长训。可选评测依赖使用 `.[eval]`，真实评测还需要对应模型 readout/decoder 与数据，接口说明不等于评测已经完成。
