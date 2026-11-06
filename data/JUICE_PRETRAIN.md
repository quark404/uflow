# JUICE Stage 1 数据结论

核查日期：2026-11-05。这里只统计 Stage 1；Stage 2 SFT 和扩展候选不计入基础池。

## 结论与规模

**对应来源已经具备，主要剩余工作是过滤、来源配比与全量训练接入，不是再下载另一套大型图像库。**

| 来源 | 当前落盘记录数 | 口径 |
|---|---:|---|
| BLIP3o Long | 29,202,153 | caption 对 |
| BLIP3o Short | 4,766,690 | caption 对 |
| BLIP3o JourneyDB | 4,107,734 | caption 对 |
| COCO train2014 | 413,986 | caption 对 |
| Caption 合计 | 38,490,563 | 不是唯一图片数 |
| Cambrian10M train | 9,198,997 | 原 64 片＋COCO 增量 1 片的候选 QA，未按本轮规则全量过滤 |

四组 caption 的记录量约为官方固定下载范围实际源记录数的 99.9929%，仅表示数量接近，不证明逐图逐文本相同。官方 QA 为 Cambrian7M 的 4,633,389 条短答记录；我们的新版候选更多，不等于有效训练量翻倍。

Cambrian 对应的 17 个来源为 GQA、COCO、LNQA、VizWiz、OODVQA、Visual Genome、DVQA、OCR-VQA、CLEVR、TallyQA、hfdata、Q-Instruct、DocVQA、PathVQA、ChartQA、AI2D、ScienceQA。它们在我们这里合为一个逻辑来源，不按物理分片增加权重。

## 保存与使用

- 路径登记：[dataset_info.json](dataset_info.json)；自有 JFS 根目录为 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/`，bucket 用户根目录为 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/`。
- 独立 Stage 1 清单：[stage1/dataset_info.json](stage1/dataset_info.json)，引用已有 JFS collection，不复制媒体；JFS 发布入口为 `uflow-data/stage1_v1/`。
- 验收配方：[stage1/README.md](stage1/README.md)。1k 候选／20 步配置不等于实际 GPU 短训已执行，更不是全量训练配方。
- 下载、转换、迁移和历史单源短训证据：[processing_info.json](processing_info.json)。已处理或短训通过不代表已经加入正式训练。

## 与论文的关系及剩余差距

论文 Appendix A.7 说明使用 38M recaptioned 图文对，图像来源包括 CC12M、SA-1B、JourneyDB；官方固定版本 `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984` 的配置和数据说明对应 BLIP3o Long/Short/JourneyDB 包。**BLIP3o 包不等于完整原版 CC12M 或 SA-1B，也不能反推出各原始来源的覆盖量。**

- 全量图文入口仍需有界内存读取和来源调度；不能去掉样本上限直接长训。
- Caption 使用显式长文本截断；QA 答案窗口、英文过滤和 Cambrian 版本仍与官方选行不同。
- 未完成跨来源去重和全局评测隔离；不为对齐官方而加入 COCO val-image QA。
- PixelProse 等扩展不自动加入基础池；BLIP3o-60k、DALL-E 3 属于 SFT 范围，原版 CC12M 元数据和 SA-1B mask 不能代替 recaptioned 目标。

详细数字差异、论文依据与验收范围统一见 [Stage 1 对比报告](../paper/STAGE1_GAP.md)；本地论文见 [paper/README.md](../paper/README.md)。Stage 2 暂不补充。
