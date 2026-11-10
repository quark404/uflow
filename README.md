# uflow

面向大规模预训练的视觉–语言–动作统一建模框架。在连续表示空间中，通过 flow matching 联合学习视觉问答、动作预测与未来视觉生成。

当前 V0 基线为 **十源全量 VQA＋caption＋ABC-130K**，图文与轨迹交替训练。
图文使用与 JUICE-pre 对齐的 `language_protocol=pre`，RoboTwin 是独立可选链路，不替换 ABC。
AI 接管先读 [ai-readme.md](ai-readme.md) 和 [AGENTS.md](AGENTS.md)。

## 模型与任务

- **统一骨干**：V/L/A 三模态 MM-RiT，当前完整配置约 3.112B 参数，从零初始化；视觉与文本使用冻结的 SigLIP2 / Flan-T5 编码器。
- **混合训练**：一个模型、一套 AdamW 优化器；按任务启用对应的生成目标和损失，支持多机多卡 DDP。
- **轨迹任务**：来源读取与任务构造解耦。当前采用主视角和英文，ABC 按 HWM 参数归一化后将动作补零至 32 维；预测窗口长度可配置。

任务与轨迹处理见 [轨迹总表](data/trajectory_datasets/HWM_DATASETS.md)，损失见 [混训损失](docs/MIXED_TRAINING_LOSS.md)，真实数据示例见 [example/](example/README.md)。当前V0已使用全量VQA+Caption+ABC，具体来源见 [当前数据](data/TRAINING_DATASETS.md)。

## 使用入口

```bash
conda activate juice
python -m scripts.train.train --config configs/vla/mixed_vqa_abc130k_debug.yaml --dry-run --world-size 4
```

新机器安装见 [环境说明](docs/INSTALL.md)。项目名为 `uflow`，包名与现有 Conda 环境名仍为 `juice`。

| 用途 | 入口 |
|---|---|
| VQA＋ABC 有界功能调试 | `configs/vla/mixed_vqa_abc130k_debug.yaml` |
| VQA＋ABC 全量 32 卡训练配方 | `configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml` |
| 本地训练、固定验证集与TensorBoard | [训练手册](docs/TRAIN.md) |
| 当前 5090 V0、32卡 batch4096 / 60k | [training_submit/5090/](training_submit/5090/README.md) |
| H20 镜像与集群提交 | [training_submit/H20/](training_submit/H20/README.md) |
| 独立仿真与通用 VQA 评测 | [evaluation/](evaluation/README.md)，两条路线分开维护 |

已有 bucket 对象只读；当前 5090 训练输出为 `/job_data/juice_train/<唯一run_name>/`，
TensorBoard 为 `/job_tboard/<唯一run_name>/`，不假定任务输出已自动同步。
评测结果放 Git 忽略的 `evaluation/.result/` 或显式指定的外部可写盘。
5090 与 H20 启动器独立维护，冻结提交不会随工作树修改。

## 数据与训练约定

| 内容 | 唯一入口 |
|---|---|
| 当前 V0 图文来源、数量与实际选源 | [data/TRAINING_DATASETS.md](data/TRAINING_DATASETS.md) |
| JUICE pretrain/SFT 来源及缺口 | [data/JUICE_PRETRAIN.md](data/JUICE_PRETRAIN.md) |
| 轨迹 action/state 转换与来源契约 | [HWM_DATASETS.md](data/trajectory_datasets/HWM_DATASETS.md) |
| RoboTwin pretrain/posttrain 计划 | [ROBOTWIN2.md](data/trajectory_datasets/ROBOTWIN2.md) |
| 论文 PDF、SHA256 与阅读记录 | [paper/](paper/README.md) |

图文流式读取 LMDB；ABC 使用已发布的 bucket 任务索引，训练按需读取图片，
不在每步扫描全部轨迹。当前使用五种轨迹任务，历史七任务库存不等于实际配方。
固定留出在训练前生成，训练排除对应图片的全部 QA/caption 和留出 episode 的全部窗口。
验证 flow loss 与官方 VQAv2 正确率、仿真成功率分开报告。

来源库存不等于可训练量，不把 train/review、单图/多图/视频混算；跨来源尚无全局图片去重保证。
正式配置、优化选择与验收边界统一维护在 [5090 手册](training_submit/5090/README.md)，不在根目录复制逐次实验记录。

## 仓库结构

| 目录 | 职责 |
|---|---|
| `juice/`、`configs/`、`scripts/` | 模型/数据/训练实现、配方和命令入口 |
| `data/`、`example/` | 数据登记/处理、任务说明与真实样例 |
| `training_submit/` | 平台提交；H20 在独立子目录 |
| `evaluation/`、`tests/` | benchmark 评测与回归测试分离，结果在 `.result/` |
| `docs/` | 安装、训练及模型设计说明 |

## 开发与文档

测试分工、依赖和本次精简边界见 [tests/README.md](tests/README.md)。
在仓库根目录、已激活的环境中运行离线 CPU 回归：

```bash
CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -t .
```

| 内容 | 文档 |
|---|---|
| 阶段计划 | [timeline.md](timeline.md) |
| 架构与技术路线 | [TECHNICAL_ROADMAP.md](TECHNICAL_ROADMAP.md) |
| 训练时间与显存结论 | [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md) |
| 启动准备与训练读取优化 | [DATA_LOADING_OPTIMIZATION.md](DATA_LOADING_OPTIMIZATION.md) |
| 数据接入、验证与迁移 | [data/README.md](data/README.md) |

## 许可

代码许可见 [LICENSE](LICENSE)，第三方代码、模型与数据的许可说明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
