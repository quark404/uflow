# 图文数据集

来源、Bucket 路径与分区以 [datasets.json](datasets.json)（或自定义仓库内 `repo://` 注册表）为准，实际选源以训练配置为准（**注册不等于入配方**）。Karpathy 仅作验证集。

## 目录结构

| 路径 | 说明 |
|---|---|
| [datasets.json](datasets.json) | 默认程序读取的来源、Bucket 路径与分区注册表 |
| [pretrain/](pretrain/README.md) | 逐源用途、适配器与限制（含 Caption） |
| [pretrain.md](pretrain.md) / [video.md](video.md) | JUICE 参考数据缺口 / 视频准备状态 |
| [conversion.yaml](conversion.yaml) / [processing.json](processing.json) | 历史 v2 转换 CLI 默认配置 / 历史转换发布收据 |
| [progress.yaml](progress.yaml) | **Legacy / Frozen**：截至 2026-11-17 的转换与发布快照 |
| [downloads/](downloads/README.md) / [configs/](configs/README.md) | 公共下载计划 / 加载检查配置（非正式配方） |

## 数据集登记

| 数据集 | 监督 | 候选标注数 | 状态 / 分区 |
|---|---|---:|---|
| VQAv2 / GQA / TextVQA / A-OKVQA / Robo2VLM | QA | 443,757 / 943,000 / 34,602 / 17,055 / 678,034 | bucket train |
| Cambrian10M | QA | 9,198,997 | 新版 65 片；已排除 COCO val 图 |
| SAT / InfoVQA / Docmatix | QA | 151,036 / 23,934 / 870,866 | `images_01/train`（单图分区） |
| COCO REM / COCOTextV2 / OK-VQA / TallyQA COCO | QA | 650,332 / 16,210 / 9,007 / 135,556 | 新 bucket LMDB |
| RoboPoint | QA | 666,578 | 已登记单图 reader，未入配方（长答案受 12-token 限制） |
| VisualWebInstruct / COCOTextV2 GPT4o | QA | 80,092 / 90 | **不用于训练**（超出 12-token 答案窗口 / 有效量过少） |
| BLIP3o Long / Short / JourneyDB / COCO train2014 / PixelProse | Caption | 29,202,153 / 4,766,690 / 4,107,734 / 413,986 / 15,054,414 | `images_01/train` |
| ALLaVA VFLAN / COCO InternVL | Caption | 194,976 / 108,265 | bucket LMDB 已发布 |
| ALLaVA LAION | Caption | 468,670 原始行 | 待全集转换（缺图/坏图按授权记录跳过） |
| COCO Karpathy | Caption | 567 | `validation-only`（113 图） |

*原 18 入口合计 67,316,574 条候选（QA 13,107,951 / Caption 54,208,623，未跨源去重）；同图 QA 与 Caption 保留各自监督。当前标准混训配方默认启用 20 个已验证图文源（约 67.02M 候选）。*

## 读取规则、独立重冻结与跨源去重

- **读取契约**：仅直读 Bucket LMDB，按 JUICE 口径使用 `128/12` 文本/答案窗口、EOS、短边 Bicubic Resize + Center Crop `224`；仅选单图分区，空 worker 流直接报错。`BLIP3o60k` / `DALL-E3` 为 `review_only`，`RoboSpatial` / `What'sUp` 仅评测。
- **独立扩源与重冻结**：锁版配方支持任意受根目录约束的 `repo://` 注册表及不可变 Bucket 清单。新增或调整 VQA 选源、权重、留出时，可通过 `scripts.train.compile_recipe --refresh-image-text-from` 独立重冻结图文计划，无需重跑或复制轨迹 SQLite 索引。
- **留出与去重**：当前 `image_text_dedup_index=null`，仅按单库内物理图片留出（扩源时不能当作跨源隔离）。如需构建跨源去重索引（按解码 RGB + 监督类型 + 原生 QA 判重，Cambrian 排在独立源之后）：

```bash
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --prepare-only --datasets <来源名...>
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --output <新JFS目录>/dedup.sqlite --datasets <训练来源名...>
```