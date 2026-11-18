# 文档入口

| 想了解什么 | 阅读 |
|---|---|
| 模型如何使用条件、生成目标，以及不参与的模态 | [架构](architecture.md) |
| 各模态的损失、权重和统计口径 | [损失](loss.md) |
| 数据如何读取，轨迹索引如何复用 | [加载](loading.md) |
| 动作表示、归一化和可选 state | [动作接口](actions.md) |
| 环境安装与模型准备 | [安装](install.md) |
| 启动训练、验证、保存和 TensorBoard | [训练](train.md) |
| 代码目录与修改位置 | [工程布局](layout.md) |
| 尚未完成的工作 | [待办](roadmap.md) |

数据源、数量、bucket 路径与准备状态统一在 [data/](../data/README.md) 维护；
硬件配置和提交方法在 [H20](../deployment/H20/README.md)、[5090](../deployment/5090/README.md) 维护。
VQA 准确率和机器人成功率见 [evaluation/](../evaluation/README.md)。

实验曲线、loss 数值和运行分析保存在 `docs/.report/`，不复制到架构或使用手册中。
[references/juice/](references/juice/README.md) 保存原论文与历史核查，不能替代当前实现说明。
