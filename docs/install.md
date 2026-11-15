# 环境与镜像

项目名为uflow；包和Conda环境暂保留`juice`，避免改变checkpoint和运行契约。
依赖范围见 [pyproject](../pyproject.toml)，平台环境分别由 [H20](../deployment/H20/README.md)
和 [5090](../deployment/5090/README.md) 管理，不因整理代码升级依赖。

## 开发环境

```bash
conda env create -f deployment/H20/environment.yml
conda activate juice
python -m pip install -e '.[train,eval]'
python -m pip check
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

已有环境只需激活及更新源码安装。H20 Conda记录为Python3.11、Torch2.7.1/CUDA12.8；
它不是5090自动兼容保证，新机器需验证驱动、真实CUDA运算、编码器及NCCL。
RoboTwin FK安装`.[piper-eef]`，仿真通信安装`.[simulation]`；TensorBoard已包含在`.[train]`，
新训练必须保留。安装这些extra不需要替换现有Torch/CUDA。
同步只带源码/配置，不复制环境、egg-info、缓存或输出软链接；测试和训练另写输出盘。

完整仿真CPU回归还需要训练URDF与RoboTwin镜像中的仿真URDF；普通开发环境缺少
`/opt/RoboTwin/assets/`不代表训练数据损坏。用匹配的Python版本安装依赖，
不能将Python3.11的二进制扩展直接挂入Python3.10训练镜像。

## 集群镜像

唯一构建来源为 [Dockerfile.h20](../deployment/H20/Dockerfile.h20)，固定依赖见
[constraints-h20.txt](../deployment/H20/constraints-h20.txt)，不在文档复制ENV/RUN全文。
发布镜像不含源码、模型、媒体或凭据；启动阶段只检查，所需离线依赖随提交准备。

| 组件 | H20镜像记录 |
|---|---|
| 发布标签 | `docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1` |
| 发布digest | `sha256:c61d8aa590819c01fd3e8a16daab65989e234229721c2cddbaa07af3d20181c3` |
| 基础镜像 | `docker.hobot.cc/dlp/base:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma` |
| 基础digest | `sha256:21161a0ba965cef62659a28298427d51dbbf36d71506486289fe1abb28771d2c` |
| Python/Torch/torchvision | 3.10.12 / 2.8.0+cu128 / 0.23.0+cu128 |
| CUDA / 实际NCCL | 12.8 / 2.27.3 |
| Transformers / WebDataset / LMDB | 5.13.1 / 0.2.111 / 2.3.0 |

底座NCCL包元数据曾为2.27.7，Torch实际依赖/加载2.27.3；构建固定2.27.3，不凭标签猜版本。
旧发布产物不含TensorBoard；当前Dockerfile已补充2.21.0，但修改文件不等于发布新镜像。
H20新1B提交携带已验证离线依赖，旧3B模板需单独解决依赖；不要覆盖旧标签。

## 构建与验收

仓库根目录执行，仅传Dockerfile，不上传本地源码或模型：

```bash
BASE=docker.hobot.cc/dlp/base@sha256:21161a0ba965cef62659a28298427d51dbbf36d71506486289fe1abb28771d2c
IMAGE=uflow:h20-runtime-local
docker pull "$BASE"
docker build --network host -t "$IMAGE" - < deployment/H20/Dockerfile.h20
docker run --rm --network none --entrypoint env --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/uflow:ro" "$IMAGE" \
  -u PYTHONPATH -u PYTHONUSERBASE JUICE_CLUSTER_IO_CONFIRMED=1 WORKING_PATH=/workspace/uflow \
  python /workspace/uflow/deployment/H20/install_runtime.py --check-only
```

pip内网源已写在Dockerfile：`art-internal.hobot.cc`的`pypi/simple`及`pytorch-virtual/simple`。
网页端填写Dockerfile指令而非shell：选正确底座，按文件添加ENV/RUN，使用新标签；
不需要COPY、文件上传或token。构建节点须能访问内网源，不能照搬开发机代理配置。
发布后拉取实际产物、归档digest并验收，再更新提交配置；平台当前使用标签而非digest引用。
非root导入通过后，仍需真实GPU/BF16/AdamW/NCCL短测和平台TensorBoard挂载/曲线验收，
小模块检查不替代完整模型、多节点训练或当前页面验证。

## 模型与输出

`JUICE_T5_DIR`、`JUICE_SIGLIP2_DIR`指定已有只读模型；视觉生成按需配置decoder目录。
模型齐全后可用`HF_HUB_OFFLINE=1`，避免训练时联网；缓存须指向独立可写目录。
输入bucket只读，开发机输出写JFS，H20集群输出`/job_data/uflow`，
TensorBoard写`/job_tboard`；迁移机器不复制旧输出软链接。
训练、验证和恢复规则见 [训练手册](train.md)，回归入口为`make test`。
