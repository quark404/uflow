# JUICE 三模态训练提交适配说明

> 这是旧三模态参考，不用于本次实验。当前只做 8 卡 Vision-Language 集群 smoke，见 `training_submit/README.md`。

本文说明如何把 `training_submit/submit_cfg.json` 从旧 HoloBrain / RoboOrchard
训练任务模板，适配到当前 JUICE-Code 的三模态 VLA 训练流程。

## 1. 背景与差异

当前 `submit_cfg.json` 是旧项目模板，不能直接用于 JUICE，主要差异如下：

| 维度 | 旧模板 | JUICE 当前实现 |
|---|---|---|
| 训练入口 | `train.py --workspace /job_data --logging_dir /job_tboard --config ...` | `scripts/train/train.py --config ... --set ...` |
| 分布式启动 | `accelerate` | README 推荐 `torchrun` |
| 三模态数据 | `all_data`，运行时编码 | `.pt` frozen-feature manifest loader |
| 输出目录 | 外部 train.py 接收 `/job_data` | `TrainConfig.output_dir` + `run_name` |
| 日志 | `/job_tboard` | `output_dir/run_name/log.jsonl` |

三模态 VLA 在 JUICE 中通过 `action_dim > 0` 开启。此时训练走
`juice.train.vla_data.make_vla_loader`，模型在 Visual / Language / Action
三个流上做 Flow Matching，且 Action 使用连续归一化坐标，不引入 State、
X-Tokenizer、RVQ 或离散动作 token。

## 2. 需要修改的位置

完整适配需要修改以下内容：

1. `training_submit/submit_cfg.json`
2. 训练入口与旧参数兼容逻辑
3. 三模态 VLA YAML 配置
4. VLA 特征缓存与 manifest 数据
5. 输出目录和日志路径

下面逐项说明。

## 3. 修改 `submit_cfg.json`

建议将 `training_submit/submit_cfg.json` 改为类似下面的内容：

```json
{
    "job_name": "juice_vla_three_modality",
    "workspace_folder": "submit-juice",
    "docker_image": "docker.hobot.cc/imagesys/robotlab-mani:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma",
    "input_bucket": "robot_lab,robot_lab2",
    "output_bucket": "robot_lab,robot_lab2",
    "num_workers": 8,
    "gpu_per_worker": 8,
    "wall_time": 14400,
    "cmd": [
        "ulimit -n 65536",
        "ln -s /horizon-bucket/robot_lab2/datasets/juice_robot_features ${WORKING_PATH}/data",
        "ln -s /horizon-bucket/robot_lab/users/yaoting.huang-labs/ckpt ${WORKING_PATH}/ckpt",
        "export PYTHONPATH=${WORKING_PATH}:$PYTHONPATH",
        "pip install -e ${WORKING_PATH}"
    ],
    "python_launcher": "torchrun",
    "python_executable": "scripts/train/train.py --config configs/vla/juice_three_modality.yaml --set output_dir=/job_data/outputs/train",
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

关键修改点：

- `cmd` 中的数据 symlink 必须指向准备好的 `.pt` 特征缓存目录。
- `PYTHONPATH` 必须包含仓库根目录 `${WORKING_PATH}`，否则无法导入 `juice`。
- 若提交平台镜像未预装 JUICE，需要保留 `pip install -e ${WORKING_PATH}`。
- `to_upload` 必须包含 `juice`、`scripts`、`configs` 和 `pyproject.toml`。
- 旧的 `robo_orchard_lab`、`projects/holobrain_internal/...` 上传项应删除。

如果提交平台只支持 `accelerate`，可以暂时保留：

```json
"python_launcher": "accelerate"
```

JUICE 在 `juice/train/trainer.py` 中通过 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`
等环境变量初始化分布式训练。使用 `accelerate` 前需要确认平台确实注入了这些
变量；如果平台支持 `torchrun`，更推荐直接使用 `torchrun`。

## 4. 训练入口与旧参数兼容

JUICE 当前入口 `scripts/train/train.py` 支持：

```bash
python -m scripts.train.train \
    --config <yaml> \
    --set key=value \
    --resume <checkpoint> \
    --max-steps <n>
```

它不识别旧模板中的 `--workspace` 和 `--logging_dir`。

### 4.1 最小改法

如果提交平台允许自由改写 `python_executable`，可以直接使用：

```bash
scripts/train/train.py \
    --config configs/vla/juice_three_modality.yaml \
    --set output_dir=/job_data/outputs/train
```

输出目录由 YAML 的 `output_dir` 和 `run_name` 决定，不依赖旧参数。

### 4.2 保留旧参数接口的改法

如果平台必须保留旧命令格式：

```bash
train.py --workspace /job_data --logging_dir /job_tboard --config config.yaml
```

可以新增一个轻量适配入口，例如 `training_submit/train.py`：

```python
from __future__ import annotations

import argparse

import yaml

from juice.train.config import TrainConfig
from juice.train.trainer import train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--logging_dir", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set needs KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(value)

    if args.workspace and "output_dir" not in overrides:
        overrides["output_dir"] = f"{args.workspace}/outputs/train"

    train(
        TrainConfig.from_yaml(args.config, **overrides),
        resume=args.resume,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
```

如果还需要把指标写入 `/job_tboard`，JUICE 目前没有 TensorBoard 输出。需要额外
给 `juice.train.trainer.train` 增加 `logging_dir` 参数，并在 rank 0 使用
`torch.utils.tensorboard.SummaryWriter` 写 scalar。否则 `/job_tboard` 只作为旧
命令兼容参数存在，不会自动产生 TensorBoard 事件。

## 5. 三模态 VLA YAML 配置

建议新建 `configs/vla/juice_three_modality.yaml`：

```yaml
run_name: juice_vla_three_modality
image_space: siglip2

train_manifests: [data/robot/train.txt]
train_manifest_counts: [123456]  # 必须是真实窗口数，不是占位 1000

action_mode: padded
action_representation: continuous
action_dim: 32
action_native_dim: 7
action_horizon: 16
action_adapter: continuous

vla_tasks: {action_policy: 1.0}

num_workers: 4

batch_size: 512
micro_batch_size: 2
grad_accum_steps: 4

num_steps: 50000
warmup_steps: 1000
learning_rate: 0.0001

output_dir: /job_data/outputs/train
compile_model: false
ckpt_every: 5000
ckpt_milestones: [10000, 30000, 50000]
save_keep: 3
```

说明：

- `action_dim > 0` 开启第三流，训练器走 VLA frozen-feature loader。
- `action_dim=32` 是模型宽度，不是机器人自由度。
- `action_native_dim` 应填写机器人原生动作维度；如果每个 `.pt` 记录带有
  `action_native_dim`，则该字段只作为无标签回退值。
- `train_manifest_counts` 必须填真实窗口总数，否则数据加权和 shard 分配会错误。
- `vla_tasks` 根据训练目标选择：
  - `{action_policy: 1.0}`：Visual / Language 为条件，只生成 Action。
  - `{joint_lva: 1.0}`：Visual / Language / Action 同时作为生成目标。
  - `{joint_va: 1.0}`：Visual / Action 联合生成。
  - 也可以按权重混合多个任务。

## 6. 多机多卡与 batch 校验

JUICE 强制要求：

```text
batch_size == micro_batch_size * grad_accum_steps * world_size
```

当前示例提交配置为 `8` 台机器、每机 `8` 卡，因此：

```text
world_size = 8 * 8 = 64
batch_size = 2 * 4 * 64 = 512
```

如果使用其他卡数，必须调整 `grad_accum_steps` 或 `batch_size`。例如：

```bash
--set grad_accum_steps=8 batch_size=1024
```

注意区分两个 `num_workers`：

- `submit_cfg.json` 的 `num_workers` 是机器数。
- `TrainConfig.num_workers` 是每个 GPU 的 DataLoader worker 数。

## 7. VLA 特征缓存数据格式

当 `action_dim > 0` 时，训练不会读取原始 WebDataset，也不会在训练时运行冻结
Encoder。每个 manifest 每行必须是一个 `.pt` 文件路径，文件内容为纯张量字典。

三模态策略至少需要：

| 字段 | Shape / 说明 |
|---|---|
| `current_vision` | `[256, 1152]`，SigLIP2 特征 |
| `instruction` | `[text_canvas, 512]` |
| `instruction_mask` | `[text_canvas]`，内容 + EOS |
| `action` | 原生 `[action_horizon, d_i]`，已归一化到 `[-1, 1]` |
| `action_native_dim` | 可选原生动作宽度 |
| `future_vision` | 可选 `[256, 1152]`，`world_model` / `joint_lva` 需要 |
| `language_plan` | 可选 `[text_canvas, 512]`，language planning 需要 |
| `language_plan_mask` | 可选 `[text_canvas]` |
| `goal_vision` | 可选 `[256, 1152]`，goal prediction 需要 |

要求：

- Visual 特征维度必须与 `image_space` 一致：SigLIP2 为 1152，WebSSL-DINO 为 1024。
- Instruction 与 Language Plan 必须独立编码，不能拼接，避免 T5 双向注意力泄漏标签。
- Action 必须使用训练集统计归一化到 `[-1, 1]`；部署时复用同一套统计。
- 先按轨迹划分数据集，再切窗口，避免相邻窗口泄漏。

## 8. 输出与日志

JUICE 当前输出结构为：

```text
<output_dir>/<run_name>/
├── config.json
├── log.jsonl
└── checkpoints/
    └── checkpoint_<step>.pt
```

因此建议在提交命令中设置：

```bash
--set output_dir=/job_data/outputs/train
```

如果平台需要 TensorBoard 指标，需要在训练器中增加 `SummaryWriter`；仅设置
`/job_tboard` 不会自动生成事件文件。

## 9. 验证步骤

先在单机单卡环境验证配置和数据 loader：

```bash
python -m scripts.train.train \
    --config configs/vla/juice_three_modality.yaml \
    --max-steps 1
```

运行三模态相关单测：

```bash
python -m unittest \
    tests.test_vla \
    tests.test_vla_data \
    tests.test_padded_action \
    tests.test_heterogeneous_action
```

真实训练仍需 GPU、完整的 `.pt` 特征缓存和正确的动作归一化统计。正式提交前应
先在少量数据上跑通一个完整 checkpoint 周期。

## 10. 常见问题

- **为什么直接改 `submit_cfg.json` 后启动失败？**
  检查 `to_upload` 是否包含 `juice`、`scripts`、`configs`、`pyproject.toml`，以及
  `cmd` 是否设置了 `PYTHONPATH=${WORKING_PATH}`。

- **为什么报 batch size 不匹配？**
  检查 `batch_size`、`micro_batch_size`、`grad_accum_steps` 是否满足
  `world_size = num_workers * gpu_per_worker` 的乘积关系。

- **为什么找不到 manifest 中的 `.pt` 文件？**
  `read_manifest` 会相对 manifest 所在目录解析路径；symlink 后目录结构必须与 YAML
  中的路径一致。

- **`action_policy` 和 `joint_lva` 怎么选？**
  机器人动作策略训练建议从 `action_policy` 开始；如果数据同时包含
  `future_vision` 和 `language_plan`，再评估 `joint_lva`。
