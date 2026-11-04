# JUICE pretrain 数据复用

核查日期：2026-11-04。目标只针对论文 **Stage 1 pretraining**，不把Stage 2 SFT、评测数据或额外扩展数据计入基础池。旧Cambrian LMDB不重新选入训练，当前使用新建Cambrian10M包。

## 结论

按原配方的**来源覆盖**统计：4组caption和17个Cambrian QA来源均已有对应train LMDB候选，已发布到自有bucket；COCO补充的 **1,760,532 QA** 已通过1k/20步GPU短训与联合加载。21个来源均有对应数据，**不等于原始选行、版本和SHA256已完全复现**，也不等于这些数据已加入正式训练。

原代码另外列入32,010条COCO验证图像QA；本项目继续隔离它们，**不为复现原配方而放入train**。当前固定revision范围的核心媒体已经下载，不应因为行数有差异就重复下载大包。

## 原配方与当前库存

“原配方行数”来自官方配置的 `train_manifest_counts`，不是跨库去重后的唯一数据量；当前库存是LMDB落盘量，尚未经过本轮模型相关过滤。

| 来源组 | 原配方行数 | 当前LMDB库存 | 状态 |
|---|---:|---:|---|
| BLIP3o-Long | 29,187,000 | 29,202,153 caption | 固定下载范围已转换、已迁移 |
| BLIP3o-Short | 4,728,000 | 4,766,690 caption | 已转换、已迁移 |
| JourneyDB | 4,197,986 | 4,107,734 caption | 已转换、已迁移 |
| COCO train2014 caption | 414,113 | 413,986 caption | 已转换、已迁移 |
| Cambrian的17个train QA来源 | 4,633,389 | 原16来源7,438,465 QA；COCO补充1,760,532 QA | 已迁移并发布统一train清单；新版本与跨来源去重口径不同，不称原选行复现 |

4组caption库存合计 **38,490,563**，原配置合计 **38,527,099**。差额36,536不能直接理解成“没下载的36,536条”；Long/Short原配置有取整，其他差异还需按版本、原始记录数与转换去重逐项核对。

原整理包已形成train的16个QA来源是：

`GQA、LNQA、VizWiz、OODVQA、Visual Genome、DVQA、OCR-VQA、CLEVR、TallyQA、hfdata、Q-Instruct、DocVQA、PathVQA、ChartQA、AI2D、ScienceQA`。

COCO原来保存在review，现新增经图像划分检查的train视图；原review保持不变且不加入训练。bucket统一train清单引用原64片与COCO补充1片，合计 **9,198,997 QA**；不物理合并、不增加独立来源权重。已完成分片元数据和发布标记核验，尚未逐图解码或完成跨来源去重。

## 尚需处理

1. **训练接入验收**：COCO的82,693图片、1,760,532 QA已在新目录发布并与旧VQA加载通过；统一65片bucket清单已发布，但尚未作为整体完成联合训练验收。原配方COCO manifest名义规模634,889条不能直接与新版数量比较；现视图排除val2014、val2017和已知probe，原review不改。
2. **原选行与跨来源核对**：新包读取的是 `Cambrian10M.jsonl`，原配方使用Cambrian7M；需要核对原17来源的标注覆盖、跨来源重复及评测隔离，不能把“图片来源相同”视为“QA相同”。COCO新分区目前只保证上述ID和同库精确去重，不声称已完成跨库去重。
3. **训练准入**：Long、新Cambrian和扩展候选PixelProse均已通过1k候选／20步短训，迁移回执及bucket完成标记均为完成；这些短测不代表全量数据已训练或已加入当前配方。

## 本轮验收范围

每套完整、单图train数据选择1,000条，使用现有2.1B VL骨干、fused AdamW短训20步，不保存调试checkpoint。QA使用原QA入口，caption使用 `lmdb_caption` 和图文pretrain目标，不冒充VQA。

SAT、InfoVQA、VisualWebInstruct、Docmatix、RoboPoint、PixelProse是扩展候选，**不自动加入JUICE Stage 1基础池**。BLIP3o-60k与DALL-E 3当前是review来源，并且属于SFT范围，本轮不拿它们替代pretrain数据。

按用户要求暂不调整32-token规则。未能选足1k、CUDA OOM或未完成20步均不能标记通过；资源OOM与数据不兼容分别记录，不能重复采样少量合格数据来凑1k。20步只能证明执行链路，不能证明收敛或全量图片验收。

运行结果与迁移回执只放JFS，旧批次查 [processing_info.json](processing_info.json) 的 `dataset_1k_training_v1`，COCO补充查 `coco_qa_train_v1`；阶段进度见 [处理状态](DATA_PROCESSING_STATUS.md)。

## 核查依据

- [JUICE论文](https://arxiv.org/abs/2610.28801)，§4.1与附录A.7：Stage 1采用recaptioned image-caption pairs与Cambrian；Stage 2的20.6M SFT不是本页的pretrain缺口。
- [官方pretrain配置固定版本](https://github.com/Ced3-han/JUICE-Code/blob/1bc0e5f34a2b47d9a4cbb5bc76821091b5994984/configs/train/pretrain_siglip2.yaml)，commit `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`，包含22个manifest；本页不以本地修改后的配置反推官方数据。
- 当前实体包、下载revision、SHA256和验收回执由 [处理记录入口](processing_info.json) 引用。新Cambrian的原标注SHA256为 `72392e70d3e08027a94f20ff7638b18e9cbf87284c4c355ffb4f07ab12fe2923`。
