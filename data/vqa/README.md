# 图文数据集（VQA & Caption）

来源、Bucket 路径与分区以 [datasets.json](datasets.json)（或受根目录约束的 `repo://` 注册表）为准，实际入训来源以训练配置为准（**注册不等于入配方**）。

## 1. 目录结构

| 路径 | 说明 |
| :--- | :--- |
| [datasets.json](datasets.json) | 程序读取的来源、Bucket 路径与分区注册表 |
| [pretrain.md](pretrain.md) / [video.md](video.md) | JUICE 参考数据缺口 / 视频数据准备状态 |
| [conversion.yaml](conversion.yaml) / [processing.json](processing.json) | 历史 v2 转换默认配置 / 分片转换与发布收据 |
| [progress.yaml](progress.yaml) | **Legacy / Frozen**：截至 2026-11-17 的转换与发布快照 |
| `configs/load.yaml` | 单图加载检查配置（非正式配方）：`python -m scripts.data.vqa.check_loading --config data/vqa/configs/load.yaml` |
| `downloads/{sources,media,cambrian_media}.json` | 历史公共下载与缺失媒体扩充计划（非运行/完成状态） |
| `pretrain/cambrian10m/{annotation,media}.json` | Cambrian10M 原始标注与扩展媒体下载计划（部分仅复核，不自动入训） |

## 2. 全量数据源登记与限制（对应 `juice/dataloader/vqa/<适配器>/`）

| 类别 | 数据集 | 适配器目录 | 监督 | 候选标注数 | 分区与使用约束 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **通用问答** | VQAv2 | `vqav2/source.py` | QA | 443,757 | bucket train；评测固定 `n1000` 严格隔离 |
| | GQA | `gqa/source.py` | QA | 943,000 | `balanced` 训练集；与 Cambrian 有图像重叠 |
| | A-OKVQA | `aokvqa/source.py` | QA | 17,055 | bucket train |
| | OK-VQA | `okvqa/source.py` | QA | 9,007 | 新 bucket LMDB；训练与评测独立划分 |
| | TallyQA (COCO) | `tallyqa/source.py` | QA | 135,556 | 新 bucket LMDB（COCO 计数子集） |
| **文字与文档** | TextVQA | `textvqa/source.py` | QA | 34,602 | bucket train；训练与评测按原生划分隔离 |
| | InfoVQA | `infovqa/source.py` | QA | 23,934 | `images_01/train` 单图分区（`review` 分区隔离） |
| | Docmatix | `docmatix/source.py` | QA | 870,866 | 仅用 `images_01/train` 单图分区 |
| | VisualWebInstruct | `visualwebinstruct/source.py` | QA | 80,092 | **禁用**：大量答案超 12-token 窗口致 worker 空流 |
| **空间与具身** | SAT | `sat/source.py` | QA | 151,036 | 单图 `images_01` 与多图 `images_02` 分开登记，单图配方不丢弃多图帧 |
| | Robo2VLM | `robo2vlm/source.py` | QA | 678,034 | bucket train（具身图像问答，独立于视频 RoboVQA） |
| | RoboPoint | `robopoint/source.py` | QA | 666,578 | 已登记单图 reader，**未入配方**（当前 128/12 抽样过滤全被拒） |
| | RoboSpatial | `robospatial/source.py` | QA | — | 仅评测 / 兼容用途，不入训练 |
| | What'sUp | `whatsup/source.py` | QA | — | 仅评测 / 兼容用途，不入训练 |
| | RefCOCO / NLVR2 | `{refcoco,nlvr2}/source.py` | QA | — | 可选定位/多图推理源，不自动加入单图配方 |
| **COCO 系列** | COCO 2014 | `coco2014/source.py` | Caption | 413,986 | `images_01/train`（`train2014` 描述，非问答） |
| | COCO InternVL | `coco_internvl/source.py` | Caption | 108,265 | bucket LMDB 已发布（英文长描述） |
| | COCO REM | `cocorem/source.py` | QA | 650,332 | 新 bucket LMDB（COCO 问答） |
| | COCOTextV2 | `cocotextv2/{source,gpt4o}.py` | QA | 16,210 / 90 | 普通版在用；`gpt4o` 版仅 5 条有效，**不用于训练** |
| | COCO Karpathy | `coco_karpathy/source.py` | Caption | 567 | **`validation-only`**（113 图），严禁入训 |
| **描述与聚合** | Cambrian10M | `cambrian10m/source.py` | QA+Cap | 9,198,997 | 新版 65 片，已排除 COCO val 图；与其他源有潜在重叠 |
| | BLIP3o Long / Short | `blip3o/{long,short}_caption.py` | Caption | 29,202,153 / 4,766,690 | `images_01/train`（另有 `instruct_60k.py` 仅作 `review_only`） |
| | JourneyDB | `journeydb/source.py` | Caption | 4,107,734 | `images_01/train` |
| | PixelProse | `pixelprose/source.py` | Caption | 15,054,414 | `images_01/train` |
| | ALLaVA | `allava/source.py` | Caption | 194,976 / 468,670 | VFLAN（194,976）已发布；LAION（468,670 原始行）待全集转换（缺/坏图跳过，不用 ZIP 替换；Instruct 不自动入训） |
| | DALL-E 3 | `dalle3/source.py` | Caption | — | **`review_only`**，不入训练 |
| **视频** | RoboVQA | `robovqa/source.py` | Video | — | 视频分区（见 [video.md](video.md)），单图配方禁用 |

*注：原 18 入口合计 67,316,574 条候选（QA 13,107,951 / Caption 54,208,623，未跨源去重）；同图 QA 与 Caption 保留各自监督。当前标准 20 源混训配方约 67.02M 候选。*

## 3. 读取规则、独立重冻结与跨源去重

- **读取契约**：仅直读 Bucket LMDB，按 JUICE 口径使用 `128/12` 文本/答案窗口、EOS、短边 Bicubic Resize + Center Crop `224`；仅选单图分区，空 worker 流直接报错。
- **独立扩源与重冻结**：新增或调整 VQA 选源、权重、留出时，可通过 `scripts.train.compile_recipe --refresh-image-text-from` 独立重冻结图文计划，无需重跑或复制轨迹 SQLite 索引。
- **留出与去重**：当前 `image_text_dedup_index=null`，仅按单库内物理图片留出（扩源时不可当作跨源隔离）。如需构建跨源去重索引（按解码 RGB + 监督类型 + 原生 QA 判重，Cambrian 排在独立源之后）：

```bash
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --prepare-only --datasets <来源名...>
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --output <新JFS目录>/dedup.sqlite --datasets <训练来源名...>
```