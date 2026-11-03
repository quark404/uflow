# uflow 技术路线

整理：**2026-11-03**。本页维护架构和技术决策；数据规模看 [README](README.md#数据概况汇报口径)，实际选源看 [训练台账](data/TRAINING_DATASETS.md)，日程看 [timeline](timeline.md)。

## 汇报摘要

**采用统一 V/L/A Flow 骨干，将来源读取、任务构造、训练和评测解耦。加载优化依靠分工扫描、批量读取与预取；计算优化依靠 micro-batch 批量化；显存优化依靠 DDP 梯度存储复用，不删模态、不换 AdamW。**

已记录结果：单机 32 CPU 进程的 ABC 全量准备约 **7 分钟**；四卡有界训练 **7.215→2.132 秒/步**，全量 D04 **约 11.79→2.547 秒/步**。全量四卡准备仍需 **32 分 19 秒**。这些是不同范围的短测，不代表多节点长训通过或已收敛，详细证据只在专项报告维护。

## 一、系统分层

```text
只读数据源：bucket / JFS（LMDB、原文件、已有 tar）
  → 来源适配：统一图文记录或 Episode
  → 启动准备：分工读取、过滤，内存构造紧凑任务区间
  → 训练采样：VQA / 轨迹域混合，按需读取图像和动作
  → 冻结编码：视觉、条件语言、目标语言分别编码
  → 统一 MM-RiT：V/L/A 独立噪声时间，按任务启用生成目标
  → 整步损失归约 → AdamW / 双 EMA → 指定运行输出目录
```

| 层 | 代码位置 | 负责什么 |
|---|---|---|
| 配方与来源登记 | `configs/`、`data/dataset_info.json` | 选择数据、任务、采样比例和运行参数；登记不等于选入训练 |
| 图文读取 | `juice/data/catalog.py`、`adapters/`、`lmdb_reader.py` | 统一样本字段，保留一图多问；只读底层存储 |
| 轨迹来源 | `juice/data/trajectories/{schema,abc130k,hwm,catalog,collection}.py` | 轨迹结构、来源语义、已有源目录与 split；不硬编码任务组合 |
| 轨迹任务 | `juice/data/trajectories/dataset.py` | 时间窗口、条件/目标、英文段边界，紧凑区间计数与按需取样 |
| 启动协作 | `juice/data/preparation.py` | CPU/Gloo 分工、结果汇合、跨 rank 一致性与错误同步 |
| 混训桥接 | `juice/train/{mixed_data,trajectory_data}.py` | 域/任务采样、DataLoader、模态编码与目标 mask |
| 模型与目标 | `juice/model.py`、`representations.py`、`juice/train/vla.py` | 三流骨干、冻结编码器、独立时间及条件/目标隔离 |
| 训练与保存 | `juice/train/{trainer,checkpoint,config}.py` | 整步有效目标归约、DDP、AdamW、EMA、保存恢复 |
| 命令与集群 | `scripts/train/`、`training_submit/` | 参数解析、资源检查和验收；复用同一个主训练循环 |
| 独立评测 | `evaluation/{simulation,vqa}/` | 仿真策略/环境分离、通用问答推理与评分；指标不混合 |

`data/` 放来源配置、整理/审计命令和数据说明；可复用读取与任务逻辑放 `juice/`；测试放 `tests/`。不要把新任务实现写进某个下载脚本，也不要为一次实验复制训练器。

训练统一走 `YamlConfig` 和标准 CLI，不复制训练循环。H20 提交放独立目录，5090 在目标机器适配；当前集群输出 `/job_data/uflow/<唯一run_name>/`，不假定自动同步 JFS。

## 二、数据与任务路线

- **统一接口，不强制统一物理格式**：现有 LMDB 原生读取；散图保留适配器；已有 WDS 可用其独立路径。当前不支持同次训练混合 WDS 与原文件流，不把转 tar 当作扩容前提。
- **来源和任务解耦**：一条轨迹可生成多个单目标/联合目标；数据集规模和任务窗口数分开统计。新增任务无需重新复制图片或重建原始 LMDB。
- **每次启动重新过滤**：复用已有源清单 catalog，但不保存筛选后的样本池/任务窗口缓存。语言、动作契约与边界检查不为速度让步。
- **当前基线有明确边界**：D04 为四基础 VQA＋单图 Robo2VLM＋ABC 英文 WAM、主视角、H16、七任务。动作沿用对应 HWM 参数后补零至 32D，不把 padding 当成动作物理语义统一；配方变更以数据台账为准。

任务定义见 [轨迹任务](data/trajectory_tasks/README.md)，存储约束见 [加载策略](data/LOADING.md)，动作接口见 [动作手册](docs/ACTION_INTERFACES.md)。

## 三、数据 load 优化路线

| 阶段 | 核心处理 | 作用 |
|---|---|---|
| 启动准备 | CPU/Gloo 分工、LMDB 批量事务、长度分块、有界 I/O、元数据预读 | 消除重复扫描和串行等待，检查结果不变 |
| 任务表示 | 紧凑锚点区间、数组化采样器，不展开任务文件 | 控制对象数量，保留任务权重及按需解码 |
| 训练取样 | 动作窗口读取、DataLoader 并行预取、初始化前启动两域 worker | 降低随机读与首批等待，结束统一释放资源 |

准备复用实际 DDP rank：本地四卡 **4×16 I/O**，4×8 集群 **每节点 8×16 I/O**；独立 CPU 基准可以开 32 进程。rank 不是 CPU 核，准备线程不是 DataLoader worker，各 rank 仍保有完整紧凑池。已有 catalog 可复用，每次训练重新过滤，不新增持久训练筛选索引。

启动耗时、随机训练吞吐、缓存影响及全量性能分别报告，方法与证据见 [加载优化](DATA_LOADING_OPTIMIZATION.md)。本地修改不热更新已提交集群快照，不另建 32→4 进程交接分支。

## 四、训练与显存路线

micro1/accum16 → micro4/accum4 保持 global64，减少小批次调用；DDP bucket-view 原地清零，避免 `no_sync` 再分配整套梯度。`domain_window_v1` 整步按域/模态/有效目标归约，保证 micro 只改变计算切分，不改变目标权重。

启动、step 与保存分别计时，有界、全量、多节点和恢复路径不互相替代。根因与结果见 [训练性能](TRAINING_PERFORMANCE.md)，公式和 mask 见 [混训损失](docs/MIXED_TRAINING_LOSS.md)。

## 五、后续按什么顺序推进

| 优先级 | 工作 | 验收依据 |
|---|---|---|
| P0 | 将已验收流水线用于获准的新集群任务 | 固定镜像、bucket 输入、真实启动/吞吐与资源；从零连续训练，不自行加 pilot 或续训 |
| P1 | 完成 Long/PixelProse/新 Cambrian 发布，确定下一版图文配方 | SHA256、评测隔离、文本过滤和采样比例；不重复加入旧库 |
| P1 | 将新增 12 轨迹源纳入下一版候选 | 独立 HWM 动作契约、时间对齐、任务配比；语言 joint 需英文分帧标注 |
| P2 | 继续优化启动和任务池内存 | 同输入、同检查/任务结果的端到端测量，不用热缓存承诺集群速度 |
| P2 | 独立仿真与 VQA benchmark 验收 | 指标、来源与结果分开，JSON 写 `evaluation/.result/`，不把回归测试当成绩 |

## 六、后续维护约定

架构更新本页，性能更新专项报告，库存更新 README/登记，实际配方更新台账；原始证据放 JFS，不复制试验流水账。七任务样例只在 `example/` 维护。保留有效测试、来源适配器和兼容接口，不把“本轮未训练”误判为废代码；存储和提交红线见 [AI 接管指南](ai-readme.md)。
