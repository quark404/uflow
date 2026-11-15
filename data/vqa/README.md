# VQA 与 Caption

此目录统一管理 QA 和图像/视频描述，不把 caption 改成问答监督。
路径与分区在 `datasets.json`，处理收据在 `processing.json`，接入规则见 [数据入口](../README.md)。

## 按数据集接入

代码在 `juice/dataloader/vqa/<数据集>/`：`sat/source.py`、`infovqa/source.py`、
`docmatix/source.py`、`cambrian10m/source.py` 等分别维护本源 `SOURCE`；
BLIP3o的long/short/60k同在 `blip3o/`，身份和监督仍分开。
Parquet字段和行转换归各来源文件；LMDB、tar解码和抽样复用共享后端。
新增来源文件后加入 `datasets/__init__.py`，登记JSON位置/分区，再显式选入训练。
`reader: {}`可使用来源默认reader；多图、视频、caption和review仍独立分区，不自动加入单图训练。
格式v1的已发布catalog也按已知来源接入同一接口，保留原reader设置、别名和物理路径。

登记表的元信息项可通过 `resolve_dataset_sources(path, dataset)` 显式解析已发布collection；
默认只选择 `images_01`，不改变原训练来源、批准状态或采样比例。
Cambrian优先使用登记的新版 `train_catalogs`，不回退旧collection补数量。

## 当前LMDB接口

| 类别 | 来源 | 接入状态 |
|---|---|---|
| 通用/具身VQA | VQAv2、GQA、TextVQA、A-OKVQA、RefCOCO、NLVR2、Robo2VLM、RoboSpatial、What'sUp | 沿用已登记reader；各源独立，旧图像策略不改 |
| 扩展VQA | SAT、InfoVQA、VisualWebInstruct、Docmatix、RoboPoint | 独立LMDB接口；SAT/VWI/Docmatix多图另外选择，InfoVQA review不进训练 |
| 通用VQA分片 | 新Cambrian10M | 复用新版train collection，不合成超级LMDB |
| Caption | COCO2014、BLIP3o Short/Long、JourneyDB、PixelProse | 已发布collection可显式解析；不把caption改成VQA |
| 待批准 | BLIP3o-60k子集、DALL-E 3 | 有LMDB但仅review，不作为训练ready |
| 视频/原文件 | RoboVQA、ALLaVA | 视频独立；ALLaVA仍是原文件reader，不冒称LMDB |

新增或修改来源后先执行：

```bash
python -m scripts.data.vqa.check_dataset --datasets sat infovqa docmatix
# 全部成员检查完成标记，每来源分区默认最多8个成员各解码一条；不是全量短训。
```

单图、多图、视频分别用 `--media-group images_01|images_02|video` 验收；不复制bucket媒体。
之后显式选入运行catalog，沿用 `check_loading` 做实际tokenizer/批次检查，再走正式入口短训。
仅“可读取”不得写成“全量数据已验证”或“已加入训练”。
完整成员图像检查可设 `--members-per-source 0`，仍不等于逐帧全量验收。

2026-11-14验收：22个数据集、23个单图分区全部通过；检查9,131个成员的完成标记/文件大小，
解码87条有界样本。包含review分区的读取验证，**不表示这些review数据可参与训练**；
本次不包含多图、视频、实际tokenizer全量过滤或GPU短训。
报告：`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/2026-11-14/dataset_categories_151522/vqa_load.json`。

## 已批准 V0 选源

下表是 2026-11-07 固定的十来源配方，不代表登记表中的所有数据都加入训练。
实际接受量以运行加载统计为准；原始 QA 和图文对不是唯一图片数。

| 来源 | 监督 | 已登记规模 | 领域 |
|---|---|---:|---|
| VQAv2、GQA Balanced、TextVQA、A-OKVQA、Robo2VLM train | VQA，五个独立来源 | 合计 2,116,448 QA | 自然图像、推理、OCR、具身问答 |
| Cambrian10M train | VQA | 9,198,997 QA；65 物理分片 | 通用问答、科学、图表、文档与 OCR |
| BLIP3o Long | Caption | 29,202,153 对 | 长图像描述 |
| BLIP3o Short | Caption | 4,766,690 对 | 短图像描述 |
| JourneyDB | Caption | 4,107,734 对 | 合成图像与描述 |
| COCO train2014 | Caption | 413,986 对 | 自然图像描述 |

六个 QA 来源合计 **11,315,445 条候选**，四个 caption 来源合计 **38,490,563 对**。
Cambrian 64 片主集合和 1 片 COCO 增量为一个逻辑来源；旧 Cambrian7M、review、
多图和视频不重复加入。COCO 增量排除 val2014/val2017 图像，不为补数量破坏评测隔离。

SAT、InfoVQA、Docmatix、PixelProse、RoboPoint、VisualWebInstruct、ALLaVA 等扩展
按登记的分区和批准状态选择，不默认加入上述十源。Robo2VLM 不是 RoboVQA；
RoboVQA 的多帧数据不当单图使用。

## 读取与训练

- V0 通过只读 LMDB 流式入口读取，有界缓冲、按需解码，不常驻千万级 Python 样本对象。
- `mixed_streaming_image_text=true` 是保留的配置键。QA 为问题→答案；caption 使用
  `caption_joint`、`caption_t2i`、`caption_i2t`，保留原生描述和截断策略。
- V0 十来源等权，图文与 ABC 轨迹按 microbatch 交替；目标域比例各 50%，不是论文原始配比。
- 该固定 V0 的 QA answer window=32、tail=0，图像224、text canvas128；
  具体 batch、worker、prefetch 和模型规模由平台当前 YAML 决定，不在数据文档复制旧参数。
- 固定验证先按物理图像身份留出，排除同图 QA/caption；不同库间尚未全局内容去重。
  留出规则和 fingerprint 写运行日志，不在每次验证重新抽取。

配方权威入口：`deployment/5090/configs/v0_bucket_dataset_info.json`；
H20 正式配方见 `deployment/H20/configs/`。登记存在不等于被配方选用。
训练只读 bucket，模型、catalog、任务缓存与媒体的物理路径不因目录归并改变。

## 处理工具

| 入口 | 职责 |
|---|---|
| `scripts/data/vqa/pretrain/` | 固定清单下载、JUICE LMDB 准备与加载检查 |
| `scripts/data/vqa/convert.py`、`cambrian10m.py`、`coco_qa_train.py` | 原包转新版本 LMDB，保留 train/review 和图像隔离 |
| `scripts/data/vqa/repack.py`、`media_groups.py` | 分片与单图/多图/视频分组 |
| `scripts/data/vqa/transfer.py`、`parallel_transfer.py` | 经授权发布，原 bucket 不覆盖、不改名 |
| `scripts/data/vqa/check_loading.py`、`inspect_sources.py` | 来源和加载检查；不替代完整 GPU 训练验收 |
| `scripts/data/vqa/packing/` | 可选 WebDataset 工具，不是 LMDB 训练前置操作 |

JUICE 覆盖和待补清单见 [pretrain.md](pretrain.md)；视频准备见 [video.md](video.md)。
现有 collection 格式、`sample_kind: caption`、来源 ID 和日志字段仍保留原契约，
不会因为目录改名使已发布集合或历史 TensorBoard 标签失效。
