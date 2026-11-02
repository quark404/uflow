# uflow

面向大规模预训练的视觉–语言–动作统一建模框架。在连续表示空间中，通过 flow matching 联合学习视觉问答、动作预测与未来视觉生成。

当前训练基线为 **VQA＋ABC-130K**；更多 VQA 和轨迹来源按统一数据接口逐步接入。阶段成果与下一步计划见 [Timeline](timeline.md)。

**AI 接管请先读 [ai-readme.md](ai-readme.md)**：存储红线、当前训练、集群提交和数据处理约定。

**阅读顺序**：[技术路线与代码分层](TECHNICAL_ROADMAP.md) → [训练手册](docs/TRAIN.md) → [每版数据配方](data/TRAINING_DATASETS.md)。技术路线统一汇总数据 load、训练时间和显存优化；本页数据表只维护库存规模与领域。

## 模型与任务

- **统一骨干**：V/L/A 三模态 MM-RiT，当前完整配置约 3.112B 参数，从零初始化；视觉与文本使用冻结的 SigLIP2 / Flan-T5 编码器。
- **混合训练**：一个模型、一套 AdamW 优化器；按任务启用对应的生成目标和损失，支持多机多卡 DDP。
- **轨迹任务**：来源读取与任务构造解耦。当前采用主视角和英文，ABC 按 HWM 参数归一化后将动作补零至 32 维；预测窗口长度可配置。

| 任务类型 | 输入 → 目标示例 |
|---|---|
| 视觉问答 | 图像＋问题 → 答案 |
| 动作预测 | 当前图像＋指令 → 动作序列 |
| 视觉预测 | 当前图像＋指令（＋动作）→ 目标/未来图像 |
| 联合生成 | 当前图像＋指令 → 未来图像＋动作序列，可加入英文子任务语言目标 |

完整定义见 [任务构造](data/trajectory_tasks/README.md) 与 [混训损失](docs/MIXED_TRAINING_LOSS.md)。

实际数据示例见 [七类轨迹任务示例](example/README.md)：同一条真实 ABC 轨迹，每类各一条，包含图像、英文文本和动作数组。

## 使用入口

已有本地环境：

```bash
conda activate juice
python -m pip check
```

新机器安装见 [环境说明](docs/INSTALL.md) 与 [H20 环境配置](environment-h20.yml)。项目名称为 **uflow**，代码包与现有 Conda 环境名为 `juice`，命令沿用该名称。

| 用途 | 入口 |
|---|---|
| 新机器配置与状态内存预检 | `python -m scripts.train.train --config ... --dry-run --world-size N` |
| VQA＋ABC 有界功能调试 | `configs/vla/mixed_vqa_abc130k_debug.yaml` |
| VQA＋ABC 全量 32 卡训练配方 | `configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml` |
| 集群提交与从零连续训练 | [集群训练说明](training_submit/H20/README.md) |

开发机只做短时验证，长训使用集群。输入 bucket 只读；本地日志、派生数据与 checkpoint 写入 JFS，当前集群运行输出写 `/job_data/uflow/<run_name>/`，不假定自动同步到 JFS，均不放入代码仓库。配置存在不代表训练成功，运行结果见专项记录。

5090 等新机器复用通用训练入口，不套用 H20 集群启动器。当前完整骨干采用未分片 DDP，不能只靠降低 micro 保证显存可用；迁移步骤和边界见 [训练手册](docs/TRAIN.md#迁移到-5090-等新机器)。

## 数据概况（汇报口径）

这里只汇总**数据名称、规模和领域**，不记录实验过程或存储路径。Cambrian LMDB 和 ABC 全量任务统计核对至 **2026-10-29**；路径见 [数据登记表](data/dataset_info.json)，整理进度与待办见 [数据状态](data/DATA_PROCESSING_STATUS.md)。

**数据库存不等于训练配方。** 实际选择、采样比例、过滤结果与运行证据统一见 [训练数据版本台账](data/TRAINING_DATASETS.md)；本文只统计数据存量，不重复维护某次任务的运行状态。

**统计口径**：QA 为问答对；源标注量、整理后的 LMDB 数量和最终可训练数量不是同一口径。跨来源尚未完成去重，不将不同集合直接相加为唯一数据总量。

### 通用 VQA

已有 LMDB 的 train 分区：

| 数据集 | 源标注规模（QA） | 领域 |
|---|---:|---|
| VQAv2 | 443,757 | 自然图像理解、通用视觉问答 |
| GQA Balanced | 943,000 | 场景关系、组合推理 |
| TextVQA | 34,602 | 场景文字识别与问答 |
| A-OKVQA | 17,055 | 视觉常识、知识问答 |
| RefCOCO | 120,624 | 指代表达理解、目标定位 |
| NLVR2 | 86,373 | 双图理解、关系推理 |
| **小计** | **1,645,411** | 不含验证/测试分区 |

### 新整理的 VQA（单图/多图分组）

2026-11-02已完成实体LMDB与全量条目读回检查，保留原始图片尺寸和完整文本：

| 数据 | 图片数／样本 | LMDB QA 数 | 领域与状态 |
|---|---:|---:|---|
| InfoVQA | 1 | 23,934 | 信息图、OCR与图文理解；单图加载接通 |
| SAT | 1 | 151,036 | 空间关系、计数与场景理解；单图加载接通 |
| SAT | 2 | 20,660 | 跨图空间推理；独立存储，不拼图、不加入当前混训 |

InfoVQA另有10条首答冲突问答保留在review。按当前128文本画布、32答案窗口加载后，两个单图库分别保留23,903／151,027条；这是运行时过滤量，不是对原文的截断或删除，也不代表已加入D04。

### Cambrian-10M 统一分片数据集（整理中）

**整个Cambrian作为一个逻辑来源，内部按图片内容哈希分片，不合成一个超大LMDB，也不按GQA、LNQA等子来源拆训练源。** 原始图片数量、任务类型和train/review仍分别组织。覆盖自然图像、科学、文档/OCR、图表、计数、空间、代码与图像质量等领域；原始来源只保留为元数据。

真正的`Cambrian10M.jsonl`已完成全量扫描：**9,784,176条对话，其中8,055,855条单图、1,728,321条无图**。按原始图像路径精确去重后有12,593,348条VQA；这是标注计数，**不是最终图片字节去重、媒体验收或训练过滤后的数量**。

全量媒体正在JFS按64个内容哈希分片槽写入；训练仍登记为一个逻辑来源，无图、caption及review独立保留。最终落盘计数以完成标记与读回报告为准，不将旧17源的Cambrian7M子集冒充完整10M，也不为名称凑数。当前配方未自动选入该数据。规则、进度及入口见[图文整理](data/image_text_lmdb/README.md)，路径见[数据登记](data/dataset_info.json)。

### 具身 VQA 与空间评估

| 数据集 | 源标注规模（QA） | 数据类型与领域 |
|---|---:|---|
| RoboVQA | 801,388 | train；多帧机器人活动、动作与事件理解 |
| Robo2VLM | 678,034 | train；单图机器人任务、目标状态判断 |
| **train 来源小计** | **1,479,422** | 不含下列评估集合 |
| RoboSpatial-Home | 350 | 仅评估；家居空间关系与场景适配性 |
| WhatsUp | 4,958 | 仅评估；物体空间关系 |

空间评估集合不计入训练规模；多帧问答数量不等于动作轨迹条数。来源说明见 [VQA LMDB](data/bucket_vqa_lmdb/README.md)。

### 轨迹数据

已登记 HWM 共享清单的 **12 类读取器、41 项来源配置**；配置数和目录数不作为轨迹数量。

| 数据来源 | 轨迹规模口径 | 领域 |
|---|---|---|
| ABC-130K | train **106,165** 条，val **1,359** 条；合计 **302,500,990** 个索引时间步 | 双臂操作、视觉–语言–动作学习 |
| RoboTwin、AgileX/Horizon/Challenge、InternData A1、Table30v2 | 全量轨迹数待按来源汇总 | 真实/仿真机器人操作 |
| DROID、LIBERO、RoboCasa | 全量轨迹数待按来源汇总 | 通用操作、桌面及厨房任务 |
| AgiBot、BEHAVIOR | 全量轨迹数待按来源汇总 | 全身操作、移动与导航 |
| RH20T | 全量轨迹数待汇总 | 多机器人操作 |
| EgoDex | 全量轨迹数待汇总 | 第一视角人手关键点与手部位姿；不是机器人控制标签 |

ABC 的英文 WAM 附加标注目录匹配 **106,165 条 train 轨迹、199 类任务**，不新增轨迹数量。上述 ABC 数量来自索引/元数据统计，不代表全量媒体与动作验收；逐帧生成的训练任务数另计，不与轨迹数相加。来源明细见 [轨迹清单](data/TRAJECTORIES.md) 与 [轨迹数据层](data/trajectory_datasets/README.md)。

#### 轨迹任务数量

**ABC 全 train 可构造 2,053,865,387 个任务窗口（约 20.54 亿），七类分项如下。** 2026-10-29 已逐条扫描全部 **106,165 条轨迹、298,290,045 个索引时间步**，复用 4×8 H20 提交版本的读取、归一化校验、英文/分词筛选与任务构造代码；不是抽样推算。

统计配置：主视角 `top`、`horizon=16`、`anchor_stride=1`、`tail=drop`；终态视觉任务使用非末帧，不受 horizon 限制。

| 任务 | 输入 → 目标 | 全量可用任务数 | 任务池占比 | 当前采样权重 |
|---|---|---:|---:|---:|
| 动作预测 `action_policy` | V_t＋L_goal → A_chunk | 296,591,405 | 14.4406% | 1 |
| 终态视觉预测 `goal_prediction` | V_t＋L_goal → V_end | 298,183,880 | 14.5182% | 1 |
| 动作条件视觉预测 `world_model` | V_t＋L_goal＋A_chunk → V_(t+H) | 296,591,405 | 14.4406% | 1 |
| 视觉＋动作联合生成 `joint_va` | V_t＋L_goal → V_(t+H)＋A_chunk | 296,591,405 | 14.4406% | 1 |
| 语言＋动作联合生成 `joint_la` | V_t＋L_goal → L_sub＋A_chunk | 288,635,764 | 14.0533% | 1 |
| 语言＋视觉联合生成 `joint_lv` | V_t＋L_goal → L_sub＋V_(t+H) | 288,635,764 | 14.0533% | 1 |
| 三模态联合生成 `joint_lva` | V_t＋L_goal → L_sub＋V_(t+H)＋A_chunk | 288,635,764 | 14.0533% | 1 |
| **合计** | **同一锚点的不同任务分别计数** | **2,053,865,387** | **100%** | **7** |

`L_goal` 是全局指令，`L_sub` 是当前阶段英文描述，`V_end` 是轨迹末帧，`A_chunk` 覆盖目标步 `t+1` 至 `t+H`。语言联合任务要求完整窗口位于同一英文段内，因此候选数更少。

新增可选任务 `world_model_no_language`：`V_t＋A_chunk → V_(t+H)`，不输入语言，仅监督未来视觉。它尚未加入上述七任务训练配方，也未计入历史全量总数；配置和真实ABC构建验收见[轨迹任务说明](data/trajectory_tasks/README.md#无语言动作条件视觉预测)。

**筛选结果**：106,152 条轨迹的英文分段通过对齐，共 600,820 段；另 13 条轨迹的分段标注被拒绝（6 条缺少有效英文文本、6 条含非拉丁文字、1 条结束时间戳错误），不生成对应语言联合任务，但保留基础任务。任务构造后的分词/长度检查额外过滤数为 **0**，因此上述七类的规则候选数与最终可用数一致。

**数量占比不等于训练配比。** 当前 VQA:ABC 为 **1:1**；ABC 内七类按权重等概率采样，目标各占轨迹曝光的 **1/7**，而不是按表中的存量占比采样。后续调整 [混训配置](configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml) 中 `vla_tasks` 的对应权重即可改变七类内部配比；它与模态 loss 权重是不同设置。

这些是可采样任务窗口，不是新增的独立图像或轨迹，也不代表已全部参与训练。本次读取全量动作与标注，但图片仍按训练方式延迟解码，未做全媒体完整性验收；其他来源的任务数不计入此表。分项报告由 [处理记录](data/processing_info.json) 的 `trajectory_inventory.abc_wam_full_task_count_report` 指向。

### Caption（单列）

**原包库存（2026-10-31核对）**：BLIP3o Long/Short/JourneyDB＋COCO train2014图片/标注共 **5,143个原包、约5.348 TB，已下载校验完成**。其中Short、JourneyDB、COCO的选定训练分区已转LMDB，Long等仍在处理；完成量与边界统一见[数据处理状态](data/DATA_PROCESSING_STATUS.md)。固定版本见[原包说明](data/juice_pretrain_vqa/README.md)，原包库存不等于可训练样本量。

ALLaVA LAION 为 **468,670 条图文记录**；ALLaVA VFLAN规模待核对，bucket原文件只读适配、不复制。旧Cambrian子集曾发布 **95,480条caption**，其中COCO 95,469条保持review、其余11条为train候选；这是历史子集，不代表本轮完整10M的覆盖。Caption单列，不计入VQA，也不自动纳入训练。

## 仓库结构

```text
uflow/
├── juice/              模型、数据适配与训练实现
├── configs/            模型和训练配置
├── data/               数据登记、处理命令与数据说明
├── example/            七类轨迹任务的真实小样本与生成入口
├── scripts/            训练及其他命令入口
├── training_submit/    集群资源与提交入口
├── tests/              回归测试与共享测试数据
└── docs/               安装、训练和模型设计说明
```

## 开发与文档

在仓库根目录、已激活的环境中运行离线 CPU 回归：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest discover -s tests -t .
```

| 内容 | 文档 |
|---|---|
| 阶段成果、今天计划与后续方向 | [Timeline](timeline.md) |
| 训练耗时、显存优化与实测结果 | [性能报告](TRAINING_PERFORMANCE.md) |
| 数据加载优化、处理性能与全量耗时估算 | [数据加载报告](DATA_LOADING_OPTIMIZATION.md) |
| 集群提交与运行验收 | [集群说明](training_submit/H20/README.md) |
| 本地依赖、H20 镜像与容器验证边界 | [环境说明](docs/INSTALL.md) |
| 数据加载、登记与扩展 | [数据入口](data/README.md) |
| 任务生成、混训配置与损失 | [任务入口](data/trajectory_tasks/README.md) · [损失设计](docs/MIXED_TRAINING_LOSS.md) |
| 代码分层、技术决策与后续优化 | [技术路线](TECHNICAL_ROADMAP.md) |
| 当前动作与可选兼容接口 | [动作手册](docs/ACTION_INTERFACES.md) |
| 固定验证集、VQA/图像评测与可选规划接口 | [评测手册](docs/EVALUATION.md) |

## 许可

代码许可见 [LICENSE](LICENSE)，第三方代码、模型与数据的许可说明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
