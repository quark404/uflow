# uflow技术路线

更新：**2026-11-04**。本页只维护架构和技术方向；数据库存见 [README](README.md#数据概况汇报口径)，实际配方见 [训练台账](data/TRAINING_DATASETS.md)，近期工作见 [timeline](timeline.md)。

## 核心方案

**统一V/L/A Flow骨干，解耦来源读取、任务构造、训练和评测。** 数据侧通过分工准备、紧凑任务池和按需读取扩容；计算侧采用micro-batch批量化；显存侧采用DDP梯度存储复用。不删模态、不换AdamW，也不通过丢弃慢样本改善性能数字。

```text
只读来源 → 来源adapter → 启动过滤与内存任务池
  → 按域/来源/任务采样 → worker按需读取 → 冻结编码器
  → V/L/A独立时间的MM-RiT → 整步损失归约 → AdamW / 双EMA
```

## 代码分层

| 层 | 位置 | 职责 |
|---|---|---|
| 配方与来源登记 | `configs/`、`data/dataset_info.json` | 选择数据和比例；库存登记不等于加入训练 |
| 图文读取 | `juice/data/{catalog,lmdb_reader}.py`、`adapters/` | 统一记录和监督边界，保留一图多问 |
| 轨迹来源 | `juice/data/trajectories/{schema,abc130k,hwm,catalog,collection}.py` | Episode、原生动作语义、时间戳、主相机及语言段 |
| 任务构造 | `juice/data/trajectories/dataset.py` | 条件/目标、horizon、有效边界与紧凑窗口 |
| 启动与混训 | `juice/data/preparation.py`、`juice/train/{mixed_data,trajectory_data}.py` | 分工过滤、域/任务采样、DataLoader与编码 |
| 模型与训练 | `juice/model.py`、`representations.py`、`juice/train/` | 三模态骨干、独立时间、loss、DDP、AdamW、EMA与保存 |
| 数据整理与部署 | `data/`、`scripts/`、`training_submit/H20/` | 下载/转换/发布、标准命令入口、平台提交 |
| 独立评测 | `evaluation/{simulation,vqa}/` | 仿真与问答分别维护，回归测试留在`tests/` |

保持一套主训练循环。新增来源实现Episode或图文adapter，新增任务修改任务规则与训练路由，不复制训练器或为每个来源再造任务生成器。

## 数据路线

- **统一接口，不强制统一文件格式**：已有bucket LMDB原生只读，散图保留adapter；已有WDS走独立图文路径，目前不能与原文件流同次混采。
- **每次启动重新过滤**：复用固定版本catalog作为来源清单，不保存持久训练筛选池，不导出全部窗口媒体。
- **来源与任务解耦**：一个episode可生成多种目标，horizon和比例可调；轨迹数、窗口数、实际曝光分别统计。
- **当前配方边界明确**：D04为基础四源VQA＋单图Robo2VLM＋ABC英文七任务，主视角、H16、来源HWM仿射后补零至32D。
- **新增源先验收**：不假设所有来源的动作与state对齐相同；有英文分帧标注才生成语言joint，不截断长答案凑可用量。

存储与接入见 [data/README.md](data/README.md)，任务见 [轨迹处理](data/trajectory_datasets/HWM_DATASETS.md)，动作契约见 [动作接口](docs/ACTION_INTERFACES.md)。

## 性能路线

| 方向 | 当前方法 | 后续验收 |
|---|---|---|
| 启动 | rank分工、批量事务、有界I/O、元数据复用 | 同输入同检查的端到端准备耗时与内存 |
| 取数 | 动作窗口、双帧并行、两域后台预取 | 全量混训的数据等待与长尾，不用热缓存证明加速 |
| 计算与显存 | micro4、整步目标归约、DDP梯度共享 | 保留完整3B、AdamW与双EMA的真实训练 |

准备I/O线程、DataLoader worker、训练rank是三种不同资源。CPU的32进程基准不等于32卡训练；启动、step和checkpoint分开报告。结果只在 [加载优化](DATA_LOADING_OPTIMIZATION.md)、[训练性能](TRAINING_PERFORMANCE.md) 更新。

## 后续重点

1. 保持单一数据读取主线，保证新增来源接入后的正确性和吞吐；不维护无验收收益的实验分支。
2. 完成新增图文bucket发布、去重与评测隔离，再确认下一版配方；caption不冒充VQA。
3. 扩展轨迹前逐来源确认动作语义、归一化与英文段，catalog发布不等于可直接全量训练。
4. 固定镜像、bucket输入和实际资源后验证多节点；不自行增加续训或长训任务。
5. 仿真与通用VQA独立验收，结果写Git忽略的`evaluation/.result/`。

## 维护约定

当前结论和操作规范留仓库；冻结源码、逐轮测试、失败堆栈与运行证据留JFS。数据路径只在登记表维护，配方只在训练台账登记，七任务样例只在`example/`维护。

bucket现有对象不覆盖、删除、改名或复制。正在运行的冻结任务不因仓库整理重启；保留有效适配器、兼容入口、回归测试和许可证。完整存储、提交与凭据约束见 [AI接管指南](ai-readme.md)。
