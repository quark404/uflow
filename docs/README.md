# 文档入口

`docs/` 存放 `uflow` 的核心架构原理、数据/动作契约、标准流水线与实验台账。

## 1. 核心架构与算法契约

| 想了解什么 | 阅读文档 |
| :--- | :--- |
| 模型如何使用条件、生成目标与注意力屏蔽机制（MM-RiT） | [模型架构](architecture.md) |
| 各模态的 Flow Matching 损失、掩码位置与混训归约口径 | [损失与指标](loss.md) |
| 动作表示（`joint` / `EEF7` / `EEF8`）、固定归一化与 State 契约 | [动作契约](actions.md) |
| 锁版加载、图文流式读取与 DataLoader 并发标准 | [数据加载](loading.md) |

## 2. 工程配置与标准流水线

| 想了解什么 | 阅读文档 |
| :--- | :--- |
| 本地环境安装、库版本对齐与预训练编码器准备 | [环境安装](install.md) |
| 新轨迹/图文源接入、发布契约与门禁验收 | [数据接入与发布](data-onboarding.md) |
| 单源建索引、编译 `recipe.lock.yaml` 与锁版提卡 | [配方编译流水线](recipe-pipeline.md) |
| 训练引擎、Batch/采样配置、续训/后训与监控标量 | [训练使用](train.md) |
| 代码仓库目录职责、新功能放置边界与分析产物路径 | [工程布局](layout.md) |

## 3. 实验台账与外部入口

- **实验尝试台账：** 消融结论与处置状态见 [docs/experiments/README.md](experiments/README.md)；详细中文分析报告统一存放于 Git 忽略的 `docs/.report/<date>/<run-id>/`。
- **数据台账与准备状态：** 统一维护于 [data/README.md](../data/README.md)。
- **硬件部署与集群提交：** 分别维护于 [H20 部署](../deployment/H20/README.md) 与 [5090 部署](../deployment/5090/README.md)。
- **Benchmark 评测：** VQA 准确率与机器人仿真成功率见 [evaluation/README.md](../evaluation/README.md)。
- **AI Agent 接管与开发红线：** 见根目录 [AGENTS.md](../AGENTS.md)（按任务路由至 `.agent/instructions/`）。
- **参考论文：** 原 JUICE 论文与阅读定位见 [references/juice/](references/juice/README.md)（不替代当前实现说明）。