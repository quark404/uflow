# JUICE Base：仅使用 Vision + Language 从零训练

> 当前 baseline 已改为按 `data/dataset_info.json` 直接读取 bucket 原始图片和标注，不复制、不打包。
> 最新数据配置与检查命令见 `data/README.md`；本文下面的 WebDataset 数据准备及旧提交示例不适用于当前 baseline。

本文件说明如何用 JUICE 原始两模态路径训练 Base。目标是先从零开始跑通
Image + Text 训练，不引入 Action、State、X-Tokenizer 或 VLA `.pt` 特征缓存。

## 1. 路径选择

当前代码已经内置两模态 Base 路径，不需要修改模型代码。判断开关是
`TrainConfig.action_dim`：

- `action_dim == 0`：原始 JUICE 图文路径。
- `action_dim > 0`：三模态 VLA 路径。

Base 配置故意不写 `action_dim`，让它保持默认值 `0`。训练器会：

1. 使用 `juice/train/data.py` 读取 WebDataset 图片和文本。
2. 使用冻结 SigLIP2 / Flan-T5-Small 编码图片和文本。
3. 使用 `joint_flow_loss` 训练 JUICE。

## 2. 数据格式

Base 需要 WebDataset，不是 VLA 的 `.pt` 特征文件。

每个 manifest 每行一个 `.tar` 文件路径。每个 WebDataset sample 至少包含：

```text
<key>.jpg  图片
<key>.txt  文本 caption
```

支持的图片后缀为：

```text
jpg jpeg png webp bmp
```

纯 caption 数据不需要 `json` sidecar。只有 QA / planning 数据才需要额外的
`json` 字段。

## 3. 准备数据

### 3.1 使用 JSONL 打包

准备 JSONL 文件，例如 `data/base_vl.jsonl`：

```json
{"image": "images/a.jpg", "caption": "a red bicycle next to a blue door"}
{"image": "images/b.jpg", "caption": "a cat sitting on a chair"}
```

运行通用打包器：

```bash
python -m scripts.data.pack_base_vl \
    --jsonl data/base_vl.jsonl \
    --out data/wds/base_vl \
    --manifest data/manifests/base_vl_train.txt
```

### 3.2 使用图片目录 + 同名 caption 文件

如果数据目录结构如下：

```text
data/images/a.jpg
data/images/a.txt
data/images/b.jpg
data/images/b.txt
```

运行：

```bash
python -m scripts.data.pack_base_vl \
    --images-dir data/images \
    --out data/wds/base_vl \
    --manifest data/manifests/base_vl_train.txt
```

## 3.5 使用本地模型目录

Base 训练需要冻结的 SigLIP2 和 Flan-T5-Small。`juice/representations.py` 现在支持
通过环境变量覆盖本地目录，默认仍走 Hugging Face Hub。

可用的本地路径：

```bash
# SigLIP2 encoder：目录完整，可以直接使用
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224

# SigLIP2 decoder：目录完整，可以直接使用
export JUICE_SIGLIP2_DECODER_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder

# Flan-T5-Small：bucket 中该目录缺少 config/tokenizer 配置文件，当前不可直接用。
# 现已补全，可直接使用：
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
```

这些目录只读使用，训练代码不会写入它们。`JUICE-2B-SigLIP2` 是从零 Base
训练不需要的预训练模型目录；当前该目录也只有 `config.json` 和 `text_head`，
缺少主模型权重，等后续需要 `init_from` 时再确认完整模型路径。

更完整的加载验证记录见 `setting.md`。

## 4. 从零训练

### 4.1 修改配置

编辑 `configs/base/base_vl.yaml`：

```yaml
train_manifests: [data/manifests/base_vl_train.txt]
train_manifest_counts: [1234]  # 改成真实样本数
```

配置没有 `init_from`，表示从随机初始化开始训练。

### 4.2 单卡 smoke test

先跑 1 步确认数据管道和模型前向反向都正常：

```bash
python -m scripts.train.train \
    --config configs/base/base_vl.yaml \
    --set batch_size=2 micro_batch_size=2 grad_accum_steps=1 compile_model=false \
    --max-steps 1
```

### 4.3 多卡正式训练

64 GPU 示例，对应提交配置中的 `8 nodes x 8 GPUs`：

```bash
torchrun --nproc_per_node 8 \
    scripts/train/train.py \
    --config configs/base/base_vl.yaml
```

配置已经按 64 GPU 计算：

```text
batch_size = micro_batch_size x grad_accum_steps x world_size
4096       = 8               x 8                x 64
```

如果只有 8 GPU：

```bash
torchrun --nproc_per_node 8 \
    scripts/train/train.py \
    --config configs/base/base_vl.yaml \
    --set grad_accum_steps=64
```

## 5. 输出

训练输出位于：

```text
<output_dir>/<run_name>/
├── config.json
├── log.jsonl
└── checkpoints/
    └── checkpoint_<step>.pt
```

默认配置输出到：

```text
outputs/train/base_vl/
```

如果需要写到大盘或任务输出目录，可以覆盖：

```bash
--set output_dir=/job_data/outputs/train
```

## 6. 提交平台配置

Base 提交配置比三模态版更简单：

```json
{
    "job_name": "juice_base_vl",
    "workspace_folder": "submit-juice-base",
    "docker_image": "docker.hobot.cc/imagesys/robotlab-mani:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma",
    "input_bucket": "robot_lab,robot_lab2",
    "output_bucket": "robot_lab,robot_lab2",
    "num_workers": 8,
    "gpu_per_worker": 8,
    "wall_time": 14400,
    "cmd": [
        "ulimit -n 65536",
        "ln -s /horizon-bucket/robot_lab2/datasets/juice_base_vl_data ${WORKING_PATH}/data",
        "export PYTHONPATH=${WORKING_PATH}:$PYTHONPATH",
        "pip install -e '${WORKING_PATH}[train]'"
    ],
    "python_launcher": "torchrun",
    "python_executable": "scripts/train/train.py --config configs/base/base_vl.yaml --set output_dir=/job_data/outputs/train",
    "to_upload": [
        "juice",
        "scripts",
        "configs",
        "pyproject.toml"
    ],
    "queue_name": "project-5090-robot-lab-bcloud-bj",
    "project_id": "horizon-labs"
}
```

注意：

- Base WebDataset 路径需要 `webdataset`，所以安装命令使用 `[train]`。
- 数据 symlink 必须指向包含 manifest 和 `.tar` shards 的目录。
- 如果没有 TensorBoard 需求，不需要 `/job_tboard`。

## 7. 验证

```bash
# 训练配置加载和基础训练单测
python -m unittest tests.test_train

# 数据打包相关单测
python -m unittest tests.test_data_packing
```

Base 跑通后，再考虑切回三模态 VLA 数据，并把配置改为 `action_dim > 0`。
