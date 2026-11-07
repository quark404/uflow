# uflow

面向大规模预训练的视觉–语言–动作统一建模框架。在连续表示空间中，通过 flow matching 联合学习视觉问答、动作预测与未来视觉生成。

当前联合训练基线为 **单图 VQA＋ABC-130K**，新增图文和轨迹来源通过统一接口接入，不自动改变训练配方。AI 接管先读 [ai-readme.md](ai-readme.md)。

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
| H20 镜像与集群提交 | [training_submit/H20/](training_submit/H20/README.md) |
| 独立仿真与通用 VQA 评测 | [evaluation/](evaluation/README.md)，两条路线分开维护 |

开发机仅做短测，长训在集群执行。已有 bucket 对象只读；本地输出放 JFS，当前集群输出放 `/job_data/uflow/<唯一run_name>/`，不假定自动同步。评测结果统一放 Git 忽略的 `evaluation/.result/`。5090 等平台在目标机器独立适配，不套用 H20 启动器。

## 数据概况（汇报口径）

库存核对：**2026-11-03**；ABC七任务数字是历史全量报告，当前选择五任务。路径见 [登记表](data/dataset_info.json)，处理、实际选源和配比见 [V0数据](data/TRAINING_DATASETS.md)。本页统计库存，不维护后台进度或逐次验收日志。

**库存不等于可训练数量或训练配方。** QA 是问答对，caption 是图文记录；train/review、多图和视频分开统计。源标注、LMDB 落盘、运行时过滤是不同口径，跨来源未完成去重，不相加为唯一总量。

### 通用 VQA

| 数据集 | 源标注规模（QA） | 领域 |
|---|---:|---|
| VQAv2 | 443,757 | 自然图像理解、通用视觉问答 |
| GQA Balanced | 943,000 | 场景关系、组合推理 |
| TextVQA | 34,602 | 场景文字识别与问答 |
| A-OKVQA | 17,055 | 视觉常识、知识问答 |
| RefCOCO | 120,624 | 指代表达理解、目标定位 |
| NLVR2 | 86,373 | 双图关系推理；已有版本为拼图，不属于原生单图训练 |

### 新整理的 VQA（单图/多图分组）

以下为已转换 LMDB 的下载范围；原始图片尺寸、完整文本与图片顺序保留：

| 数据集 | 单图 train QA | 其他分区 QA | 领域 |
|---|---:|---:|---|
| InfoVQA | 23,934 | review 10 | 信息图、OCR |
| SAT | 151,036 | 多图 20,660 | 空间关系、计数、跨图推理 |
| VisualWebInstruct | 80,092 | 多图 17,202 | 网页图文、数学与长推理 |
| Docmatix | 870,866 | 多图 1,249,547 | 文档理解、问答 |
| RoboPoint | 666,578 | — | 空间定位、坐标与指向 |
| 新 Cambrian10M | 基础7,438,465；COCO补充1,760,532 | review 5,127,016 | 自然图像、科学、OCR、图表、计数等 |

新 Cambrian 是**一个逻辑来源、64 个内容哈希分片槽**，不合成超级大库；上表是已转换下载范围，不等同原论文 Cambrian7M。旧 Cambrian 子集不再用于后续选源。COCO以新增train视图补齐，原review保持隔离。
COCO补充与原64片作为同一Cambrian来源登记，不额外增加来源权重；验收和统一版本发布进度只在状态页维护，两部分记录数不称跨来源去重后的唯一QA数。

多图独立存储，不拼图、不取首图凑单图。VisualWebInstruct 按现行文本规则仅保留 175 条，RoboPoint 长坐标答案尚未通过短训；因此不能把 LMDB 库存直接标成可训练量。验收与新增数据步骤见 [data/README.md](data/README.md)。

### 具身 VQA 与空间评估

| 数据集 | 源标注规模（QA） | 数据类型与领域 |
|---|---:|---|
| RoboVQA | 801,388 | train；多帧机器人活动、动作与事件理解 |
| Robo2VLM | 678,034 | train；单图机器人任务、目标状态判断 |
| RoboSpatial-Home | 350 | 仅评估；家居空间关系与场景适配性 |
| WhatsUp | 4,958 | 仅评估；物体空间关系 |

RoboVQA 视频/多帧不加入当前 D04 单图混训；评估集合不计入训练规模。

### 轨迹数据

| 数据范围 | 轨迹规模 | 领域 |
|---|---|---|
| ABC-130K | train **106,165**，val **1,359** | 双臂操作、视觉–语言–动作学习 |
| 新增 HWM 12 源 | 集合别名去重后 **187,807 train** | 真实/仿真机器人操作 |
| DROID、LIBERO、RoboCasa、InternData 等其他已登记来源 | 全量数量待逐源确认 | 桌面、厨房、移动及其他操作 |

新增 12 源包括 Challenge 三源、Horizon 五源、AgileX，以及 RoboTwin 1.0/2.0/Piper。全量 catalog 已发布至 bucket，复用 ABC 的来源/任务接口；默认四个非语言目标任务，未接入英文分帧标注。**目录发布不等于训练就绪**：AgileX源内夹爪语义混用仍需明确契约，当前12源全量训练未通过。

ABC英文WAM匹配全部train轨迹、199类任务，不新增轨迹数量。规模基于元数据，不代表全量媒体验收；逐源说明与转换状态见 [轨迹总表](data/trajectory_datasets/HWM_DATASETS.md)。

#### 轨迹任务数量

**ABC 全 train 共 2,053,865,387 个可采样任务窗口（约 20.54 亿），不是单条轨迹或抽样推算。** 全量扫描 106,165 条轨迹、298,290,045 个索引时间步；主视角 `top`、`horizon=16`、`anchor_stride=1`、`tail=drop`。终态视觉使用非末帧，不受 horizon 限制。

| 任务 | 输入 → 目标 | 全量任务数 | 基线权重 |
|---|---|---:|---:|
| `action_policy` | V_t＋L_goal → A_chunk | 296,591,405 | 1 |
| `goal_prediction` | V_t＋L_goal → V_end | 298,183,880 | 1 |
| `world_model` | V_t＋L_goal＋A_chunk → V_(t+H) | 296,591,405 | 1 |
| `joint_va` | V_t＋L_goal → V_(t+H)＋A_chunk | 296,591,405 | 1 |
| `joint_la` | V_t＋L_goal → L_sub＋A_chunk | 288,635,764 | 1 |
| `joint_lv` | V_t＋L_goal → L_sub＋V_(t+H) | 288,635,764 | 1 |
| `joint_lva` | V_t＋L_goal → L_sub＋V_(t+H)＋A_chunk | 288,635,764 | 1 |
| **合计** | **同一锚点的不同任务分别计数** | **2,053,865,387** | **7** |

`L_goal` 为全局指令，`L_sub` 为阶段英文描述，`V_end` 为末帧；ABC 的动作目标对齐 `t+1…t+H`，其他来源不照搬此语义。语言 joint 要求完整窗口位于同一英文段：106,152 条轨迹的 600,820 段通过，13 条的分段被拒绝但保留基础任务；任务构造后额外分词/长度过滤为 0。

**任务库存比例不是训练配比。** D04 的 VQA:ABC 为 **1:1**，ABC 七任务各权重 1、目标曝光各 1/7；可在混训配置的 `vla_tasks` 调整，不与模态 loss 权重混淆。

可选 `world_model_no_language`（V_t＋A_chunk → V_(t+H)）不计入历史七任务总数。上述窗口不是新增图像或轨迹，也不代表全部已训练；图片延迟解码。分项报告入口：`processing_info.json → trajectory_inventory.abc_wam_full_task_count_report`。

### Caption（单列）

| 数据集 | 已转换图文记录 | 分区 / 领域 |
|---|---:|---|
| COCO train2014 | 413,986 | train；自然图像描述 |
| BLIP3o-Short | 4,766,690 | train；短描述 |
| BLIP3o-Long | 29,202,153 | train；长描述 |
| BLIP3o JourneyDB | 4,107,734 | train；生成图像描述 |
| PixelProse | 15,054,414 | train 扩展候选；详细图像描述 |
| BLIP3o-60k | 已下载子集 35,664 | review；不称完整 60k |
| DALL-E 3 | 19,004 | review；未按描述 QA 口径发布 |

已有 bucket 的 ALLaVA LAION 为 468,670 条，VFLAN 规模待核对，仅只读适配。Caption 不计入 VQA，不自动纳入 D04；pretrain 来源覆盖与缺口见 [data/JUICE_PRETRAIN.md](data/JUICE_PRETRAIN.md)。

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
