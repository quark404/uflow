# JUICE 参考集合：Pretrain + SFT（2026-11-07 快照）

对照外部 JUICE-Code-pre 的 SigLIP2 预训练与微调配方；现行选源、去重与发布状态见 [data/vqa/README.md](README.md) 与 `datasets.json`。集群仅读取 Bucket（`/horizon-bucket/robot_lab/users/yaoting.huang-labs/`），不直读 JFS。

## 1. Pretrain（Stage 1）

参考配方：60k steps、batch 4096、lr `4e-4`、warmup 5000；Caption `[0.556, 0.222, 0.222]`、QA 强制 I2T（128 文本槽 / window 12 / tail 0.1）。当前 V0 加入了轨迹与扩展来源（SAT、InfoVQA、Docmatix 等）且来源等权，并非严格复现原配方。

| 参考集合 | 参考配置行数 | 当前覆盖与差异 |
|---|---:|---|
| BLIP3o Long | 29,187,000 | 已入 V0（29,202,153 对） |
| BLIP3o Short | 4,728,000 | 已入 V0（4,766,690 对） |
| JourneyDB | 4,197,986 | 已入 V0（4,107,734 对，待核版本/选行） |
| COCO train2014 caption | 414,113 | 已入 V0（413,986 对） |
| Cambrian 17 类 QA | 4,665,399 | 已入 V0（新版 65 片 / 9,198,997 候选，已排除 COCO val 图像） |

> 4 组 Caption 已齐，**无需**为 V0 重下原始 SA-1B tar/mask 或 CC12M；主要差距在版本对齐、配比、去重与评测隔离。

## 2. SFT（Stage 2）

参考配方：15k steps、batch 1024、lr `1e-4`、warmup 250（从 Stage 1 60k 初始化）；Caption T2I、QA I2T。**V0 未执行此阶段。**

| 参考 SFT 集合 | 参考配置计数 | 当前状态与缺口 |
|---|---:|---|
| BLIP3o finetune60k | 3,776,625 (`ft60k_r64_x75`) | 已转子集 35,664 对（`review_only`），范围不全 |
| DALL-E3 | 989,248 (t2i) / 59,584 (cap) | 已转 19,004 对（`review_only`），待核版本并批准 |
| ShareGPT4o Image | 2,377,284 (t2i×52) | 未登记，缺媒体、转换与清单 |
| VQAv2 rewritten v2 | 3,010,000 (`s13_x7`) | 普通 VQAv2 可读，缺重写答案与 SFT 清单 |
| Cambrian v2 / VG / VizWiz | 4,505,498（合计） | 基础来源已有，缺 v2 选行、模板与重复清单 |
| Cambrian MCQ / ScienceQA MCQ | 433,570 / 53,130 | 缺专门 MCQ 选项/解释模板与清单 |
| COCO val-image QA | 32,010 | **主动排除**，防止破坏评测隔离 |
| SFT Caption 辅助桶 | 5,352,759（合计） | 原 Caption 已有，缺对应筛选与组合清单 |

## 3. 下一步待补项

1. **V0 固化**：锁定版本、跨源去重与评测隔离，不重下已批准的 4 组 Caption。
2. **Stage 2 补齐**：做 JUICE SFT 时补齐 ShareGPT4o Image、BLIP3o60k 缺失范围及重写/MCQ 模板，先验收 `review_only` 资产。
3. **显式构建清单**：为 Stage 2 生成选行与重复采样清单（不可仅靠调高 source weight 替代）；新缓存写至新版本目录。

*注：JMaze/VSP 属 Stage 3 合成任务；RoboTwin2 轨迹计划见 [robotwin.md](../trajectory/robotwin.md)。*