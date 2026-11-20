# 文档入口

`docs/` 存放 `uflow` 的核心架构原理、数据/动作契约与日常使用手册。

## 1. 核心架构与算法契约

| 想了解什么 | 阅读文档 |
| :--- | :--- |
| 模型如何使用条件、生成目标与注意力屏蔽机制（MM-RiT） | [模型架构](architecture.md) |
| 各模态的 Flow Matching 损失、掩码位置与混训归约口径 | [损失与指标](loss.md) |
| 动作表示（`joint` / `EEF7` / `EEF8`）、固定归一化与 State 契约 | [动作契约](actions.md) |
| 图文流式读取、轨迹离线任务索引复用与并发长尾分析 | [数据加载](loading.md) |

## 2. 工程配置与运维指南

| 想了解什么 | 阅读文档 |
| :--- | :--- |
| 本地环境安装、库版本对齐与预训练编码器准备 | [环境安装](install.md) |
| 启动训练、Batch/采样配置、固定留出验证与 TensorBoard 监控 | [训练使用](train.md) |
| 代码仓库目录职责、新功能放置边界与分析产物路径 | [工程布局](layout.md) |
| 阶段性技术目标与待办准入标准 | [项目待办](roadmap.md) |

## 3. 关联台账与外部入口

- **数据台账与准备状态：** 统一维护于 [data/README.md](../data/README.md)（包含 VQA 与轨迹的 bucket 路径、数量及验收状态）。
- **硬件部署与集群提交：** 分别维护于 [H20 部署](../deployment/H20/README.md) 与 [5090 部署](../deployment/5090/README.md)。
- **Benchmark 评测：** VQA 准确率与机器人仿真成功率见 [evaluation/README.md](../evaluation/README.md)。
- **AI Agent 接管与开发红线：** 见根目录 [AGENTS.md](../AGENTS.md)，专项 SOP 索引与按任务加载表见 [.agent/README.md](../.agent/README.md)。
- **实验报告与参考资料：** 实验曲线与中文分析报告统一存放于 Git 忽略的 `docs/.report/<date>/<run-id>/`（不混入使用手册）；原论文与历史核查见 [references/juice/](references/juice/README.md)（不替代当前实现说明）。