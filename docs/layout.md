# 工程布局

模型行为见 [架构](architecture.md)，全局红线与开发规范见 [AGENTS.md](../AGENTS.md) 及 [.agent/README.md](../.agent/README.md)（SOP 索引与路由）。
本页只说明代码和资料放在哪里。

## 目录职责

| 目录 | 职责 |
| :--- | :--- |
| `juice/model/` | 编码器、MM-RiT 主干、动作表示、采样与解码 |
| `juice/dataloader/common/` | LMDB、分布式准备与共享读取 |
| `juice/dataloader/vqa/<dataset>/` | 按来源适配 VQA/caption；通用存储 reader 放 adapters |
| `juice/dataloader/trajectory/<category>/` | 按类别和来源读取 episode，处理相机、时序与机器人语义 |
| `juice/dataloader/trajectory/common/` | 共享表示转换、归一化和 FK 契约 |
| `juice/dataloader/trajectory/tasks.py`、`loader.py`、`juice/dataloader/mixed.py` | 任务窗口、轨迹采样与图文/轨迹混合批次 |
| `juice/tasks/` | 来源无关的任务定义、多模态模板与输入/目标构造 |
| `juice/training/` | 唯一训练引擎、loss、验证、优化器与 checkpoint |
| `juice/eval/` | 核心评测逻辑与指标计算 |
| `juice/utils/` | 分布式通信、计时、日志与通用底层工具 |
| `scripts/{data,train,inference,eval}/` | 可复用 CLI 命令，不放硬件资源配置 |
| `deployment/{H20,5090,model_server}/` | 训练与平台配置、平台镜像、提交入口与模型推理服务 |
| `data/{vqa,trajectory}/` | 来源登记、路径、归一化表和准备状态，不放 Python 实现或媒体 |
| `evaluation/{vqa,simulation}/` | 独立 benchmark；回归测试不冒充评测 |
| `tests/<subsystem>/` | 按被测模块分类（`model`、`dataloader`、`training`、`deployment`、`evaluation` 等） |
| `examples/` | 小规模任务与视觉生成样例 |
| `docs/` | 安装、架构与训练手册；中文分析报告放 `docs/.report/` |
| [`docs/experiments/`](experiments/README.md) | 轻量实验尝试台账：评测口径、结论和处置，不替代分析报告 |

## 新内容放置

- **新图文来源：** `juice/dataloader/vqa/<dataset>/source.py`，转换工具在 `scripts/data/vqa/`，来源说明在 `data/vqa/pretrain/`。
- **新轨迹来源：** `juice/dataloader/trajectory/<category>/<dataset>.py`，复用共享 Episode/reader；来源无关的任务规则放 `juice/dataloader/trajectory/tasks.py` 或 `juice/tasks/`。
- **选源、路径、归一化和任务配置：** 放 `data/`；collection 是逻辑来源视图，不另打包一份媒体。
- **新训练任务：** 扩展共享目标和路由，不为单个数据集复制训练器。
- **新硬件配方：** 只放对应 `deployment/<硬件>/` 子目录，不加入通用架构文档。

所有训练与平台配置统一放在 `deployment/H20/` 或 `deployment/5090/`，禁止在仓库根目录重建 `configs/`；数据和评测子模块可维护各自的配置目录。

目录调整需同步 import、配置路径、提交打包和链接，不增加旧目录转发层（Compatibility wrappers）。
数据路径由登记表管理，动作契约随 checkpoint 保存；历史快照不改名、不迁移。

## 分析与产物

- [tensorboard](../.codex/skills/tensorboard/SKILL.md) 负责事件读取；
- [debug](../.codex/skills/debug/SKILL.md) 负责故障定位；
- [results-analysis](../.codex/skills/results-analysis/SKILL.md) 负责训练趋势和统计。

中文分析报告与图表放 Git 忽略的 `docs/.report/<date>/<run-id>/`，评测收据和视频放 `evaluation/.result/`，定性视觉生成结果放 `examples/.vision/`。
数据集、checkpoint、trace 和冻结源码快照（`~/uflow-operations/`）保留在仓库外；清理文档不删除这些产物。
