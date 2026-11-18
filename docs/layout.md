# 工程布局

模型行为见 [架构](architecture.md)，开发约束见 [.agent/](../.agent/README.md)。
本页只说明代码和资料放在哪里。

| 目录 | 职责 |
|---|---|
| `juice/model/` | 编码器、MM-RiT、动作表示、采样与解码 |
| `juice/dataloader/common/` | LMDB、分布式准备和共享读取 |
| `juice/dataloader/vqa/<dataset>/` | 按来源适配 VQA/caption；通用存储 reader 放 adapters |
| `juice/dataloader/trajectory/<category>/` | 按类别和来源读取 episode，处理相机、时序与机器人语义 |
| `juice/dataloader/trajectory/common/` | 共享表示转换、归一化和 FK 契约 |
| `trajectory/tasks.py`、`loader.py`、`dataloader/mixed.py` | 任务窗口、轨迹采样、混合批次 |
| `juice/training/` | 唯一训练引擎、loss、验证、优化器与 checkpoint |
| `scripts/{data,train,inference,eval}/` | 可复用命令，不放硬件资源配置 |
| `deployment/{H20,5090,model_server}/` | 平台配置与启动；模型服务 |
| `data/{vqa,trajectory}/` | 来源登记、路径、归一化表和准备状态，不放实现或媒体 |
| `evaluation/{vqa,simulation}/` | 独立 benchmark；回归测试不冒充评测 |
| `tests/<subsystem>/` | 按被测模块分类 |
| `docs/` | 用户手册；实验报告放 `.report/` |

## 新内容放置

- 新图文来源：`juice/dataloader/vqa/<dataset>/source.py`，转换工具在 `scripts/data/vqa/`，来源说明在 `data/vqa/sources/`。
- 新轨迹来源：`trajectory/<category>/<dataset>.py`，复用 Episode/reader；来源无关的任务规则放 `tasks.py`。
- 选源、路径、归一化和任务配置：放 `data/`；collection 是逻辑来源视图，不另打包一份媒体。
- 新训练任务：扩共享目标和路由，不为数据集复制训练器。
- 新硬件配方：只放对应 `deployment/` 子目录；不加入通用架构文档。

目录调整需同步 import、配置路径、提交打包和链接，不增加旧目录转发层。
数据路径由登记表管理，动作契约随 checkpoint 保存；历史快照不改名、不迁移。

## 分析与产物

[tensorboard](../.codex/skills/tensorboard/SKILL.md) 负责事件读取；
[debug](../.codex/skills/debug/SKILL.md) 负责故障定位；
[results-analysis](../.codex/skills/results-analysis/SKILL.md) 负责训练趋势和统计。

报告与图表放 Git 忽略的 `docs/.report/`，评测收据和视频放 `evaluation/.result/`。
数据、checkpoint、trace 和冻结提交保留在仓库外；清理文档不删除这些产物。
