# 数据处理状态

更新：**2026-11-02**。本页只汇总存储和适配进度；实时状态以登记目录中的进度文件和真实进程为准，不维护PID流水账。规模与领域总览见[项目README](../README.md#数据概况汇报口径)，路径与版本见[dataset_info.json](dataset_info.json)。

## VQA

| 数据范围 | 当前状态 | 使用边界 |
|---|---|---|
| VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM | bucket现有LMDB读取与训练已接通 | D04的5个VQA来源；不复制bucket数据 |
| RefCOCO、NLVR2 | 已有LMDB与读取适配 | 未加入D04；NLVR2现有版本为左右拼图，不是原生双图编码 |
| RoboVQA | bucket已有，多帧读取检查可用 | 视频/多帧数据，当前单图混训不用 |
| InfoVQA | 实体单图库 **23,934 QA**；冲突review另存10 QA | 与旧5源真实联合加载通过；正式模型GPU联合短训尚未做 |
| SAT-v2 | 实体单图 **151,036 QA**、双图 **20,660 QA** | 单图与旧5源联合加载通过；双图保留独立图片，不选入当前混训 |
| Cambrian10M全量 | 原始 **9,784,176条对话**已扫描，所需媒体已下载；64个内容哈希分片槽转换中 | 一个逻辑数据集，不按子来源拆训练源；最终落盘计数和全量验收未完成 |
| Cambrian7M旧子集 | 17源旧VQA LMDB已完成 | 历史产物，不冒充完整10M，不与新包重复选用 |
| ScienceQA | 旧Cambrian已发布 **12,436 QA**；官方问题与split标注已下载 | 基础QA不等于完整MCQ/解释任务已适配；不以test替代train |
| VisualWebInstruct、Docmatix、RoboPoint | 原始LMDB分别为 **97,294 / 2,120,413 / 666,578 QA** | 选定范围，不是各自全集；多图/长文本/坐标语义与训练验收仍需逐项确认 |

单图库按128文本画布、32答案窗口加载后，InfoVQA与SAT分别保留23,903、151,027条；这是运行时过滤量，不是删改落盘原文，也不代表已经加入D04。

## Caption

下表为图文记录数，不是描述QA数量，也不是已参加训练的样本数。转换依据为自有JFS集合的 `collection.json` 与 `conversion_status.json`。

| 来源 | 已确认的处理范围 | 状态与边界 |
|---|---:|---|
| COCO train2014 | 413,986 caption | 选定训练图片的LMDB已完成，不按“×2”放大库存 |
| BLIP3o-Short | 4,766,690 caption | 1,815个训练分片已完成 |
| BLIP3o JourneyDB | 4,107,734 caption | 411个训练分片已完成 |
| BLIP3o-Long、PixelProse | 固定下载范围 | LMDB仍在后台转换，不在本页维护不断变化的中间累计量 |
| BLIP3o-60k | 已下载子集35,664 caption | 8个媒体包已转换，保持review；不是完整60k |
| DALL-E 3 | 19,004 caption | 67个分片已转换，保持review；未按旧描述QA口径发布 |
| ALLaVA等bucket来源 | 复用已有文件与adapter | 不复制媒体，不自动混入VQA＋轨迹配方 |

TextCaps、PixMo-Cap、LAION-COCO、原版CC3M/CC12M、DFN-5B不能因其他集合可能包含它们就标为已独立处理；新增前另行核对来源登记、媒体、许可与评测重叠。

## 如何判断是否可用

1. **下载完成**：固定清单与文件校验通过。
2. **转换完成**：完成标记、真实LMDB和数量核对通过。
3. **加载通过**：正式tokenizer、真实图片及与旧来源的混合加载通过。
4. **训练通过**：正式模型GPU短训通过，再显式加入训练配置和[数据台账](TRAINING_DATASETS.md)。

四个阶段不能混称。原始行数、图片数、QA数和caption数分开统计；集合之间尚未完成全局去重，不把整张表相加作为净新增训练量。具体操作见[处理指南](DATA_PREPARATION.md)。
