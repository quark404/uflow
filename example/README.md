# 七类轨迹任务示例

每类各一条真实样本，均取 ABC-130K 的 `roll_the_towels` 同一轨迹、同一锚点 **t=300**。主视角 `top`，图像 **224×224**，动作 horizon **16**；没有多相机、额外 State 输入或中文任务文本。

- 输入指令：`roll the towels`。
- 当前英文子任务：`Flatten the green-and-white striped towel on the worktable.`，所在区间为 `[179, 597)`。
- 短期未来图像：第 **316** 帧；动作序列：目标步 **301～316**。
- 终态视觉预测使用第 **4640** 帧，不是第 316 帧，也不默认代表操作成功。

## 每类一个

| 示例 | 干净输入 | 生成目标 |
|---|---|---|
| [action_policy](abc130k/action_policy/sample.json) | 当前图像＋全局指令 | 动作序列 |
| [goal_prediction](abc130k/goal_prediction/sample.json) | 当前图像＋全局指令 | 轨迹末帧 |
| [world_model](abc130k/world_model/sample.json) | 当前图像＋全局指令＋动作序列 | 第 316 帧 |
| [joint_va](abc130k/joint_va/sample.json) | 当前图像＋全局指令 | 第 316 帧＋动作序列 |
| [joint_la](abc130k/joint_la/sample.json) | 当前图像＋全局指令 | 当前英文子任务＋动作序列 |
| [joint_lv](abc130k/joint_lv/sample.json) | 当前图像＋全局指令 | 当前英文子任务＋第 316 帧 |
| [joint_lva](abc130k/joint_lva/sample.json) | 当前图像＋全局指令 | 当前英文子任务＋第 316 帧＋动作序列 |

`sample.json` 的 `condition` 和 `target` 严格分开。动作仅在 `world_model` 中作为已知输入；联合任务的子任务文本、未来图像和动作是预测目标，不泄漏到输入。没有监督的模态不出现在 `target` 中。

## 时间与标签边界

- 本轨迹从原始 4,678 步去静态帧后保留 4,641 步，索引为 `0..4640`；H 按保留步计算，不保证固定的物理时长。
- 英文子任务是分段弱监督，不是每帧人工标注。区间采用零基、左闭右开；选择原标注第一条英文描述，不回退到中文。
- `joint_la/lv/lva` 要求 `segment.start <= t` 且 `t+H < segment.end_exclusive`。在 `[179,597)` 段内，t=580 保留，t=581 因未来帧进入下一段而跳过；不带子任务语言的 `joint_va` 不受这个分段约束。
- ABC reader 的 `action_targets[s]` 对齐观测步 s，因此 t=300 的目标动作切片为 `[301:317]`，不是 `[300:316]`；这是 ABC 的约定，不推广为所有来源的 `state[t]=action[t-1]`。

模型对目标V/L/A独立采样噪声时间、同次前向联合预测，不是先生成语言再输入动作。预处理和规则见[轨迹处理](../data/trajectory_datasets/HWM_DATASETS.md)和[混训损失](../docs/MIXED_TRAINING_LOSS.md)；本目录七任务例子不是当前五任务配方。

## 图像与动作

| 当前帧：300 | 短期未来帧：316 | 轨迹末帧：4640 |
|---|---|---|
| ![Current](abc130k/shared/vision_step_000300.png) | ![Future](abc130k/shared/vision_step_000316.png) | ![Terminal](abc130k/shared/vision_step_004640.png) |

七个样本通过相对路径共用 `abc130k/shared/` 中的小文件，不重复保存相同数据：

- `action_native.npy` / [action_native.csv](abc130k/shared/action_native.csv)：真实 **[16,14]** 动作，CSV 带目标步与关节/夹爪字段名。
- `action_native_mask.npy`：**[16,14]** 原始动作有效性。
- `action_model_32.npy`：训练预处理得到的 **[16,32] float32** 动作；先按 HWM 参数计算 `(action-shift)/scale`，再在尾部补 18 维零，不裁剪到 `[-1,1]`。
- `action_step_mask.npy`：**[16] bool**，与训练器一致，表示有效动作时间步；动作作为目标时，补零维也参与监督。
- [trajectory.json](abc130k/trajectory.json)：轨迹身份、英文区间、动作字段、归一化参数、来源及文件校验值。

图片保留训练加载后的 RGB 像素，JSON 中的视觉 `tensor_shape` 为 `[1,3,224,224]`（视角数、通道、高、宽）。这里只导出编码器之前的真实媒体/文本及已预处理动作，不伪造冻结编码器特征，也不是可以直接传给原始 LMDB loader 的新训练格式。

## 读取示例

在仓库根目录执行；所有路径相对于对应的 `sample.json`：

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image

sample_path = Path("example/abc130k/joint_lva/sample.json")
sample = json.loads(sample_path.read_text())
with Image.open(sample_path.parent / sample["condition"]["vision"]["path"]) as image:
    current_image = np.array(image.convert("RGB"))
actions = np.load(sample_path.parent / sample["target"]["action"]["path"], allow_pickle=False)
print(sample["condition"]["instruction"])
print(sample["target"]["language_plan"])
print(current_image.shape, actions.shape)
```

## 重新生成

使用 `juice` 环境，在仓库根目录运行。`JUICE_T5_DIR` 指向已安装的本地 Flan-T5 tokenizer；命令只做 CPU 单轨迹处理，不下载权重、不训练、不修改 bucket。输出目录必须不存在，不覆盖现有示例。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m example.generate --output /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/development/outputs/seven-task-example
```

这七个小样本按要求保存在 `example/` 供查看，完整数据和运行产物仍留在 JFS/bucket；不改变训练使用全量 ABC 的配方或采样比例。
