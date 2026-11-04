# 数据处理状态与待办

更新：**2026-11-03**。本页只汇总存储和适配进度，不维护PID流水账。规模与领域见[项目README](../README.md#数据概况汇报口径)，数据集路径见[dataset_info.json](dataset_info.json)，实时进度与运行证据见[processing_info.json](processing_info.json)。JUICE Stage 1来源与缺口见 [pretrain数据复用](JUICE_PRETRAIN.md)。

## VQA

| 数据范围 | 当前状态 | 使用边界 |
|---|---|---|
| VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM | bucket现有LMDB读取与训练已接通 | D04的5个VQA来源；不复制bucket数据 |
| RefCOCO、NLVR2 | 已有LMDB与读取适配 | 未加入D04；NLVR2现有版本为左右拼图，不是原生双图编码 |
| RoboVQA | bucket已有，多帧读取检查可用 | 视频/多帧数据，当前单图混训不用 |
| InfoVQA | 单图 **23,934 QA**、review的10 QA均已发布到自有 `infovqa/` | 单图1k/20步GPU短训通过；review隔离，不自动加入D04 |
| SAT-v2 | 单图 **151,036 QA**、双图20,660 QA均已发布到自有 `sat/` | 单图1k/20步GPU短训通过；双图不进入本轮验收 |
| Cambrian10M原整理包 | **已完成转换与验收**：16来源train **7,438,465 QA**；review **5,127,016 QA**（包含原COCO），64个哈希分片槽 | 原包bucket迁移继续；整理完成不等于COCO训练分区当时已补齐 |
| Cambrian COCO QA补充分区 | **82,693图片、1,760,532 QA**；全量标注、1k/20步GPU短训、四库SHA256迁移和bucket旧四源联合加载均通过 | 已在Cambrian增量目录发布；统一train版本仍等原包迁移，原review不改，不另列来源 |
| Cambrian7M旧子集 | 17源旧VQA LMDB已完成 | 仅保留历史产物；后续不用旧版，等待新版10M完成后接入，不纳入本次迁移 |
| ScienceQA | 旧Cambrian已发布 **12,436 QA**；官方问题与split标注已下载 | 基础QA不等于完整MCQ/解释任务已适配；不以test替代train |
| VisualWebInstruct | 已迁移：单图 **80,092 QA**、多图17,202 QA | 单图全量读取完成，但现行文本规则仅保留175条；长推理答案和数学符号需专项适配，未做GPU短训 |
| Docmatix | 已迁移：单图 **870,866 QA**、多图1,249,547 QA | 单图1k/20步GPU短训通过；初测资源OOM另记，不判为数据错误 |
| RoboPoint | 原始LMDB **666,578 QA**，已迁移 | 1k短测在准备阶段超时；多点坐标长答案受现行文本规则限制，未通过，不截断目标凑数量 |

单图库按128文本画布、32答案窗口加载后，InfoVQA与SAT分别保留23,903、151,027条；这是运行时过滤量，不是删改落盘原文，也不代表已经加入D04。

**11月2日全量加载验证已完成**：上述四套单图train与旧5源合计 **3,242,376 QA / 1,081,219图片组**，全部读取并按现行英文、Flan-T5、128文本画布、32答案窗口规则过滤，**2,750,090 QA实际进入内存**；没有抽样上限或持久训练筛选索引。使用16个CPU进程、每进程4个I/O线程，全量准备耗时 **328.83秒**，含9源各自首个4条batch的读图、分词和混训batch预处理共 **340.79秒**，均通过，图像形状 `[1,3,224,224]`。

这项历史验证是**全量QA准备＋按需读图**，不是遍历解码全部图片，也不是GPU训练；不代表集群吞吐、跨库去重或评测隔离已验收。11月3日新增的GPU验收是单来源VL训练，未做VQA＋ABC联合验收；原库 `not_selected` 标记不改，获准配置通过显式训练批准读取train候选。全量CPU报告查 `single_image_full_load`，新GPU报告查 `dataset_1k_training_v1`。

### 自有bucket迁移

**当前布局**为用户目录直属的 `<dataset>/images_01/`（单图）、`images_02/`（所有>=2张的多图）或 `video/`（视频），不再按具体多图数量拆目录；原始图片数量和顺序留在元数据里，VQA/caption、train/review继续隔离。本批无新增视频来源，不复制bucket已有视频数据。

首批10套已全部发布：SAT、InfoVQA、VisualWebInstruct、Docmatix、RoboPoint、COCO train2014、BLIP3o-60k已下载子集、DALL-E 3、BLIP3o-Short、JourneyDB。**2,659/2,659原始成员、约3.96 TiB**已完成源/目标SHA256校验；JFS原件保留，不重复迁移已有bucket版本。

新一批仅针对1k/20步GPU短训通过的 **BLIP3o-Long、PixelProse、新Cambrian10M**，写各自全新bucket数据集目录。**11月3日改为三源并行**：PixelProse保持原进程和2个复制线程；Long、新Cambrian各由独立进程、1个复制线程处理。源清单不变，train/review边界保留，Cambrian无图文本review留JFS。总览查 `processing_info.json → derived_collections.dataset_1k_training_v1.migration_status`，各来源证据在 `parallel_migration`。

旧队列预建但未写数据的两个目录已做独立归属预约，每个成员只允许一个新发布者写入；PixelProse完成后结束旧队列的后续阶段，防止重复复制。不是恢复或覆盖中断文件，已有bucket对象不修改。原冻结计划、PixelProse原进度和验收回执保留。

只有出现 `TRANSFER_COMPLETED.json` 才算整套发布完成。数据迁移、短训通过不自动修改D04或启用caption/多图训练。

**COCO补充已增量发布，不重跑原Cambrian迁移。** 13.98 GiB四个LMDB文件已核对源/目标SHA256，新增目录的 `TRANSFER_COMPLETED.json` 已发布；与旧四源完成bucket联合加载。原64个train片和COCO补充1片作为同一个Cambrian来源：JFS清单65片元数据及每片首图读回通过，bucket统一版本由后台流程等待原迁移完成后新增发布。旧清单、review与媒体不修改，跨两批QA去重仍未完成。入口查 `processing_info.json → derived_collections.coco_qa_train_v1`。

已发布bucket数据的有界VQA＋caption混训完成100步；实际来源及范围见[训练数据台账](TRAINING_DATASETS.md#2026-11-03数据接入验收)，不是全量或集群验收。

### 1k/20步GPU验收

**9套通过**：SAT、InfoVQA、Docmatix、COCO caption、BLIP3o-Short、JourneyDB、BLIP3o-Long、PixelProse、新Cambriantrain QA。使用2,102,169,216参数VL骨干、fused AdamW；每套选1,000条、完成20次优化更新，loss/梯度有限，不保存checkpoint。

大库短测从4个随机完整物理分片中选足1k，避免跨几千分片打开元数据；不改变正式训练采样策略，也不代表全部分片都经过GPU训练。Docmatix/COCO初测遇到其他进程占用显存，换卡从零复验通过；不续训、不换SGD、不缩骨干。VisualWebInstruct按当前规则仅175条，RoboPoint长坐标列表准备超时，均未通过1k要求，不重复采样或截断数据。

1k是当次选择的内存池，不是已被GPU完整遍历的数量：SAT的micro1实际曝光20条，其他通过的micro4短测曝光80条。该验收只证明短训练链路，不能替代全部1k图片或全量数据的GPU验收。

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
| BLIP3o-Long | 29,202,153 caption | 2,875个分片已完成；1k/20步GPU短训通过 |
| PixelProse | 15,054,414 caption | 3,524个分片已完成；1k/20步GPU短训通过，属于扩展候选 |
| BLIP3o-60k | 已下载子集35,664 caption | 8个媒体包已转换，保持review；不是完整60k |
| DALL-E 3 | 19,004 caption | 67个分片已转换，保持review；未按旧描述QA口径发布 |
| ALLaVA等bucket来源 | 复用已有文件与adapter | 不复制媒体，不自动混入VQA＋轨迹配方 |

TextCaps、PixMo-Cap、LAION-COCO、原版CC3M/CC12M、DFN-5B不能因其他集合可能包含它们就标为已独立处理；新增前另行核对来源登记、媒体、许可与评测重叠。

## 轨迹扩展

2026-11-03新增独立12源入口：Challenge三源、Horizon五源、AgileX、RoboTwin 1.0/2.0/Piper。原始bucket只读，复用ABC的Episode和任务构造，采用各自HWM动作表并补零到32维。

每源两条真实轨迹的主图、四任务、归一化和运行时动作窗口检查通过；12个全量目录已完成并发布到自有bucket固定版本，集合别名去重后187,807条train。ABC清单也统一到 `-labs/catalog/`，内容不变。当前训练入口不读取JFS catalog；版本与发布/加载收据查 `processing_info.json → trajectory_inventory`。未接入英文分帧子任务，未做本轮GPU训练或修改已提交集群快照。操作入口只维护在[轨迹README](trajectory_datasets/README.md#catalog版本发布)。

## 下一步

- 完成新一批Long/PixelProse/Cambrian的bucket发布与SHA256校验；不覆盖、改名、删除或重拷已有目标。
- 等原Cambrian迁移完成后发布统一train版本，COCO补充已发布且加载通过。按原JUICE选行核对来源与跨两批QA重复，不宣称新10M就是原7M。
- 32-token问题本轮按用户要求暂不改。VisualWebInstruct与RoboPoint保持未通过；caption不冒充VQA，短测不自动成为正式联合训练版本。
- ScienceQA复用已有图片和官方标注，保留完整问题、选项与解释条件，不用裸“why?”生成任务。PixMo/DataComp缺失媒体另行确认；PixMo已发现15个train/评测重叠hash须排除，LVIS/Objects365和旧补包不自动恢复。
- 其他轨迹逐来源确认动作时间对齐、HWM归一化与英文段，不能照搬ABC语义；全量ready/failed以登记的状态报告为准。

接入步骤与验收标准只维护在[数据README](README.md#新数据集接入与验收)，实际训练选择只维护在[数据台账](TRAINING_DATASETS.md)。详细证据留JFS，不在本页追加流水账。
