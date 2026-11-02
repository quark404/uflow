# 数据处理状态与待办

更新：**2026-11-02**。本页只汇总存储和适配进度，不维护PID流水账。规模与领域见[项目README](../README.md#数据概况汇报口径)，数据集路径见[dataset_info.json](dataset_info.json)，实时进度与运行证据见[processing_info.json](processing_info.json)。

## VQA

| 数据范围 | 当前状态 | 使用边界 |
|---|---|---|
| VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM | bucket现有LMDB读取与训练已接通 | D04的5个VQA来源；不复制bucket数据 |
| RefCOCO、NLVR2 | 已有LMDB与读取适配 | 未加入D04；NLVR2现有版本为左右拼图，不是原生双图编码 |
| RoboVQA | bucket已有，多帧读取检查可用 | 视频/多帧数据，当前单图混训不用 |
| InfoVQA | 单图 **23,934 QA**、review的10 QA均已发布到自有 `infovqa/` | 新路径与旧5源联合加载通过；review隔离，不参加训练；未做GPU短训 |
| SAT-v2 | 单图 **151,036 QA**、双图20,660 QA均已发布到自有 `sat/` | 新路径与旧5源联合加载通过；双图独立存储，不参加当前单图训练；未做GPU短训 |
| Cambrian10M全量 | 原始 **9,784,176条对话**已扫描，所需媒体已下载；64个内容哈希分片槽转换中 | 一个逻辑数据集，不按子来源拆训练源；最终落盘计数和全量验收未完成 |
| Cambrian7M旧子集 | 17源旧VQA LMDB已完成 | 仅保留历史产物；后续不用旧版，等待新版10M完成后接入，不纳入本次迁移 |
| ScienceQA | 旧Cambrian已发布 **12,436 QA**；官方问题与split标注已下载 | 基础QA不等于完整MCQ/解释任务已适配；不以test替代train |
| VisualWebInstruct | 已迁移：单图 **80,092 QA**、多图17,202 QA | 单图全量读取完成，但现行文本规则仅保留175条；长推理答案和数学符号需专项适配，未做GPU短训 |
| Docmatix | 已迁移：单图 **870,866 QA**、多图1,249,547 QA | 单图全量读取完成，现行文本规则保留474,398条；仍为候选，未做GPU短训 |
| RoboPoint | 原始LMDB **666,578 QA** | 已转换的选定范围，不是全集；坐标语义与训练验收待确认 |

单图库按128文本画布、32答案窗口加载后，InfoVQA与SAT分别保留23,903、151,027条；这是运行时过滤量，不是删改落盘原文，也不代表已经加入D04。

**全量加载验证已完成**：上述四套单图train与旧5源合计 **3,242,376 QA / 1,081,219图片组**，全部读取并按现行英文、Flan-T5、128文本画布、32答案窗口规则过滤，**2,750,090 QA实际进入内存**；没有抽样上限或持久训练筛选索引。使用16个CPU进程、每进程4个I/O线程，全量准备耗时 **328.83秒**，含9源各自首个4条batch的读图、分词和混训batch预处理共 **340.79秒**，均通过，图像形状 `[1,3,224,224]`。

这是**全量QA准备＋按需读图**，不是遍历解码全部图片，也不是GPU训练；不代表集群吞吐、跨库去重或评测隔离已验收。VisualWebInstruct、Docmatix的候选标记保持 `not_selected`，本轮用正式reader和预处理做只读验证，**没有通过或改动正式 `VQAStream` 的训练准入**。报告统一查 `processing_info.json` 中的 `single_image_full_load`。

### 自有bucket迁移

**当前布局**为用户目录直属的 `<dataset>/images_01/`（单图）、`images_02/`（所有>=2张的多图）或 `video/`（视频），不再按具体多图数量拆目录；原始图片数量和顺序留在元数据里，VQA/caption、train/review继续隔离。本批无新增视频来源，不复制bucket已有视频数据。

后台迁移计划包含10套已完成下载范围：SAT、InfoVQA、VisualWebInstruct、Docmatix、RoboPoint、COCO train2014、BLIP3o-60k已下载子集、DALL-E 3、BLIP3o-Short、JourneyDB，源LMDB合计约 **3.96 TiB**。只迁移已完成实体库；原分片混有单图/多图时先在JFS按两组拆分并核对完整覆盖，不重做问答或过滤。旧Cambrian、仍转换中的新版Cambrian/BLIP3o-Long/PixelProse排除。

实时进度、冻结清单及文件SHA256统一查 `processing_info.json` 的 `derived_collections.bucket_dataset_lmdb_v1`。**计划已启动，不等于10套全部迁移完成**；每套目标目录只有出现 `TRANSFER_COMPLETED.json` 才算该套发布完成。训练仍只选显式批准的单图train，不因多图、caption或review迁移而自动启用。

**SAT / InfoVQA已完成新布局验收**

两套共4个分区（SAT单图/多图、InfoVQA的train/review）已发布，16个 `data.mdb` 均完成源/目标完整SHA256校验，原始完成标记一致。JFS原件保留，无覆盖、改名、删除。

SAT/InfoVQA新bucket单图路径此前已与旧5源通过正式 `VQAStream`＋DataLoader联合加载；本轮9源全量QA验证见上文。**所有数据输入均为bucket路径；未启动GPU训练、未验证集群挂载、未改变D04。** 多图和review已迁移，但不进入单图训练加载验证。

配置名称 `bucket_sat_vqa_images01_train`、`bucket_infovqa_vqa_images01_train` 继续兼容，主表仅按SAT、InfoVQA各登记一次，不同时选对应JFS副本。旧 `uflow/vqa_lmdb/` 版本不改名、不删除，历史登记查 `processing_info.json` 的 `archive`。迁移方法见[数据README](README.md#jfs迁移到自有bucket)。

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

## 下一步

- 完成当前已转换数据的bucket发布，核对失败项与SHA256；不重复启动或覆盖中断目录。新版Cambrian完成后再验收最终数量，不使用旧7M代替。
- SAT/InfoVQA完成跨库重复、许可和评测隔离确认；获准后做正式模型GPU联合短训，明确权重并登记新配方，现有D04不自动改变。
- VisualWebInstruct优先确认原生 `short_answer` 的短答任务适配，不截断长推理原文；Docmatix确认文本过滤与正式训练准入，RoboPoint确认坐标语义。多图和caption另行设计入口，不改adapter标签混入单图VQA。
- ScienceQA复用已有图片和官方标注，保留完整问题、选项与解释条件，不用裸“why?”生成任务。PixMo/DataComp缺失媒体另行确认；PixMo已发现15个train/评测重叠hash须排除，LVIS/Objects365和旧补包不自动恢复。
- 其他轨迹逐来源确认动作时间对齐、HWM归一化与英文段，不能照搬ABC语义；全量ready/failed以登记的状态报告为准。

接入步骤与验收标准只维护在[数据README](README.md#新数据集接入与验收)，实际训练选择只维护在[数据台账](TRAINING_DATASETS.md)。详细证据留JFS，不在本页追加流水账。
