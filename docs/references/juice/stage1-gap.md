# JUICE Stage 1：历史缺口核查（2026-11-05）

> **历史快照**：仅记录 2026-11-05 核查结论；现行 VQA 选源与接入状态见 [data/vqa/pretrain.md](../../../data/vqa/pretrain.md)。

**核心结论**：基础数据源已齐全（4 组 Caption 落盘量达官方源记录的 **99.9929%**，无需补下载 SA-1B/CC12M），主要差距在**有界内存流式读取、过滤后比例校准与跨源评测隔离**。

## 1. Caption 与 QA 库存对比

| Caption 来源 | 官方源记录数 | 当前 LMDB | 差额 |
|---|---:|---:|---:|
| BLIP3o Long | 29,202,492 | 29,202,153 | −339 |
| BLIP3o Short | 4,766,724 | 4,766,690 | −34 |
| BLIP3o JourneyDB | 4,109,986 | 4,107,734 | −2,252 |
| COCO train2014 | 414,113 | 413,986 | −127 |
| **合计** | **38,493,315** | **38,490,563** | **−2,752** |

| QA 口径 | 官方（Cambrian7M） | 当前（Cambrian10M） |
|---|---|---|
| 来源与规模 | 17 源 / 4,633,389 条短答 | 原 16 源 + COCO train 补充 / 9,198,997 条候选（未全量过滤） |
| 混合占比 | Caption ~89.3% / QA ~10.7% | 直接拼接 QA 占比会升至 ~19.3%，全量训练须按 89/11 调度 |

## 2. 本轮已补充

- 新增 `data/stage1/` 联合清单与 1k/20 步有界验收配置，JFS 入口 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/stage1_v1/dataset_info.json`（不复制媒体）。
- 新增 `caption_overflow: truncate`（仅 Stage 1 四组 Caption 启用，对齐官方截断行为并保留 EOS；其余清单仍默认 reject）。
- 抽样解码（40 条）与 `--dry-run` 通过；**未执行** 1k/20 步真实 GPU 训练。

## 3. 全量 60k 阶段待补工程项

1. **有界内存流式读取**：`juice/dataloader/vqa/raw.py` 全量载入内存，不可直接开全量长训，须切流式读取。
2. **过滤后比例校准**：按真实 tokenizer 与 12-token 答案窗口过滤后，将有效分布对齐约 89/11。
3. **全局评测隔离**：跨 GQA / VG / TallyQA 等来源核对验证/probe 图像防泄漏。
4. **纯图文验证与显存验收**：适配纯 Stage 1 内置验证；2.1B 配置模型状态下界约 `50.45 GB/rank`，须在多卡集群完成实测后再启 60k 长训。