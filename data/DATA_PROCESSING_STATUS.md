# 数据处理结论

整理日期：2026-11-05。汇总已有文档与验收记录，不是本次重新扫描全部媒体或查询后台进程的结果。保存地址查 [dataset_info.json](dataset_info.json)，状态文件和回执查 [processing_info.json](processing_info.json)，实际训练选源查 [训练数据选择](TRAINING_DATASETS.md)。

## VQA

| 数据范围 | 已有结论 | 未覆盖的边界 |
|---|---|---|
| VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM | bucket 只读加载与历史 D04 训练链路接通 | 不代表新增数据已加入 D04 |
| InfoVQA / SAT | 单图 23,934 / 151,036 QA；已发布，单源 1k/20 步通过 | review 10 / 多图 20,660 QA 不进入单图训练 |
| Docmatix | 单图 870,866 QA；已发布，单源 1k/20 步通过 | 多图 1,249,547 QA 另存，不进入单图验收 |
| Cambrian10M | train 候选 9,198,997 QA；统一 65 片清单已发布，COCO 增量验收通过 | 新版不等同原 Cambrian7M；统一全集训练、跨两批去重未完成；review 5,127,016 QA 隔离 |
| VisualWebInstruct | 单图 80,092、多图 17,202 QA 已迁移 | 现行过滤仅保留单图 175 条，未通过 1k GPU 短训 |
| RoboPoint | 666,578 QA 已迁移 | 长坐标目标受过滤限制，短测准备超时，未通过 |
| RefCOCO / NLVR2 / RoboVQA | 原有媒体与适配器保留 | NLVR2 为拼图；RoboVQA 为多帧；不是原生单图训练准入证明 |
| Cambrian7M 旧子集 | 历史产物保留 | 不与新版重复选用；ScienceQA 的基础 QA 不等于完整 MCQ/解释任务 |

2026-11-02 的九源全量 CPU 准备：源记录 3,242,376 QA／1,081,219 图片组，过滤后 2,750,090 QA；准备 328.83 秒，含首批加载 340.79 秒。该结果不是全图片解码、GPU 训练或集群吞吐；报告键为 `single_image_full_load`。

## Caption

| 数据范围 | 落盘量 | 结论 |
|---|---:|---|
| Stage 1 四组 caption | 38,490,563 对 | 已转换并迁移；各组数量与论文差异只维护在 [Stage 1 结论](JUICE_PRETRAIN.md) |
| PixelProse | 15,054,414 对 | 扩展候选；单源 1k/20 步通过，迁移回执见 `dataset_1k_training_v1` |
| BLIP3o-60k 已下载子集 | 35,664 对 | 已转换，保留 review，不称完整 60k |
| DALL-E 3 | 19,004 对 | 已转换，保留 review，属于 SFT 范围 |
| ALLaVA 等已有 bucket 来源 | 复用原文件 | 不复制媒体，不自动加入混训 |

原版 CC12M 的 URL/caption 元数据不等于可用图片全集；SA-1B 原始媒体未下载。其他未独立核实的来源也不能因为 BLIP3o 可能包含它们，就标为独立处理完成。

## 轨迹

- ABC：106,165 条 train、1,359 条 val；catalog 已发布至自有 bucket。历史七任务共 2,053,865,387 个可采样窗口，不是新增轨迹或实际曝光量。
- HWM 扩展 12 源：集合别名去重后 187,807 条 train，catalog 已发布；每源两条真实轨迹的主图、四任务、动作契约检查通过。
- 扩展全集 GPU 训练与英文分帧任务未完成，AgileX 夹爪语义仍需确认。更多来源的调查不等于训练准入。
- 目录版本、归一化、语言和任务规则分别见 [轨迹数据层](trajectory_datasets/README.md)、[来源调查](TRAJECTORIES.md)；不在此重复技术细节。

## 验收与发布边界

- 单源 20 步、bucket 图文混训 100 步的范围集中在 [训练数据选择](TRAINING_DATASETS.md#2026-11-03数据接入验收)，不重复维护实验流水账。
- 迁移完成以 `TRANSFER_COMPLETED.json` 和相应 SHA256 回执为准，不能根据目录存在或旧 Running 日志判断；不重复复制已发布数据。
- 单图、多图、视频及 train/review 分开保存；JFS 和 bucket 副本不重复计数。
- 下载、转换、加载、GPU 短训、全量训练分别记录，任何一项都不能替代其他项。

## 剩余问题

1. Stage 1：有界内存全量加载、来源比例、有效过滤量、验证入口和跨源评测隔离。
2. 扩展 VQA：VisualWebInstruct／RoboPoint 长目标适配；ScienceQA 完整任务契约。
3. 扩展轨迹：逐来源动作时间对齐、夹爪语义、英文段与全量训练验收。

不在本页维护 PID、复制线程、重试过程或旧提交状态；原始证据保留在登记的 JFS／bucket 路径。
