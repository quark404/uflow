# 图文数据集

来源、Bucket 路径和分区以 [datasets.json](datasets.json) 为准；选源以实际训练配置为准。
历史 20 入口配方使用 `deployment/5090/configs/v0_bucket_dataset_info.json`；Karpathy 独立保留为验证集。
注册不等于入配方，也不等于全量验收。

新增数据处理流程见[数据接入规范](../../.agent/instructions/data.md)。

## 目录和文件

| 位置 | 作用 |
|---|---|
| [pretrain/](pretrain/README.md) | 按数据集或同源系列查看用途、适配器和限制，caption 也在这里；不改变原始 split 和准入状态 |
| [datasets.json](datasets.json) | 程序读取的来源、存储位置及分区登记，不等于训练选择 |
| [conversion.yaml](conversion.yaml) | 旧 v2 转换任务的配置，原位保留：转换和发布 CLI 仍将它用作默认输入 |
| [progress.yaml](progress.yaml) | **Legacy / Frozen**：截至 2026-11-17 的转换、发布和短训快照，原位归档，不判断当前运行状态 |
| [processing.json](processing.json) | 历史原始数据、转换和发布收据入口；也保留旧轨迹 catalog 引用 |
| [downloads/](downloads/README.md) | 公共来源的下载计划，不是已下载完成清单 |
| [configs/](configs/README.md) | 数据加载检查配置，不决定正式训练配比 |
| [pretrain.md](pretrain.md)、[video.md](video.md) | JUICE 参考数据缺口 / 视频准备状态 |

## 按数据集登记

| 数据集 | 监督 | 原生候选标注 / 已转换监督对 | 当前分区或状态 |
|---|---|---:|---|
| VQAv2 | QA | 443,757 | bucket train |
| GQA Balanced | QA | 943,000 | bucket train |
| TextVQA | QA | 34,602 | bucket train |
| A-OKVQA | QA | 17,055 | bucket train |
| Robo2VLM | QA | 678,034 | bucket train，非RoboVQA |
| Cambrian10M | QA | 9,198,997 | 新版65片；排除COCO val图 |
| SAT | QA | 151,036 | images_01/train；不混两图分区 |
| InfoVQA | QA | 23,934 | images_01/train；不混review |
| Docmatix | QA | 870,866 | images_01/train |
| RoboPoint | QA | 666,578 | 已登记单图训练 reader，未入配方；历史 128/12 抽样暴露长答案限制 |
| VisualWebInstruct | QA | 80,092 | 按用户要求不再用于训练；一个 worker 分片的 2,375 条均超出 12-token 答案窗口 |
| BLIP3o Long | Caption | 29,202,153 | images_01/train |
| BLIP3o Short | Caption | 4,766,690 | images_01/train |
| JourneyDB | Caption | 4,107,734 | images_01/train |
| COCO train2014 | Caption | 413,986 | images_01/train |
| PixelProse | Caption | 15,054,414 | images_01/train |
| ALLaVA LAION | Caption | 468,670原始行 | 缺图按授权记录并跳过；散图损坏，同源ZIP回读已单图验证，全集待转换 |
| ALLaVA VFLAN | Caption | 194,976 | bucket LMDB已发布，152,521图 |
| COCO InternVL | Caption | 108,265 | 新bucket LMDB，108,260图 |
| COCO Karpathy | Caption | 567 | validation-only，113图 |
| COCO REM | QA | 650,332 | 新bucket LMDB，117,305图 |
| COCOTextV2 | QA | 16,210 | 新bucket LMDB，16,210图 |
| COCOTextV2 GPT4o | QA | 90 | 128/12有效5条，过少，不用于 pretrain |
| OK-VQA | QA | 9,007 | 新bucket LMDB，8,996图 |
| TallyQA COCO | QA | 135,556 | 新bucket LMDB，66,935图 |

原18入口合计67,316,574条候选（QA13,107,951、caption54,208,623），
不是跨来源去重后的数量；新增来源按完整转换收据计数，Karpathy不计入训练。
同图不同QA、不同描述及QA/caption保留各自监督，不把caption改成QA。

## 去重、固定验证与来源验收

“来源验收”不是新数据类型，是确认登记数据确实可用于训练：

| 层级 | 必须完成 | 当前状态（2026-11-15） |
|---|---|---|
| 原生LMDB | 完整标注转换、写入图片全部解码、计数/格式核对 | 七个新增分区已发布；ALLaVA未全就绪 |
| bucket发布 | 独占新路径、SHA256回读、保留JFS和发布收据 | 七个新增分区完成，见progress |
| 全集隔离 | 当前按LMDB内物理图片留出，不使用跨库索引 | 跨来源重复图片可能同时出现在训练和验证中 |
| 联合训练 | 全图文+19轨迹，无OOM、验证/保存/TensorBoard正常 | micro8子集200步通过；此前全集500步在第10步后退出 |

去重入口 `scripts/data/vqa/deduplicate.py` 以解码RGB+监督类型+原生问题/答案判重；
不同编码但相同RGB可识别，近似图片/语义近义句不属于精确重复。Cambrian聚合源排在独立源之后。
固定留出按LMDB内物理图片，关联图片的全部QA/caption从训练排除；不混review/evaluation分区。
只写独立索引，不改LMDB；新索引的bucket目标是
`juice_artifacts/vqa_extended/v3_21_sources_20261116/dedup.sqlite`，尚未发布且不适用于当前20来源。
当前版本采用 `image_text_dedup_index=null`，不保证跨来源去重和隔离；以下索引构建步骤仅供后续需要时使用。
每个数据集在JFS生成独立索引，默认32个CPU进程×16个I/O线程；数据和规则未变时重复使用。
如需跨库去重，新增或更换数据集时只扫描缺失的来源，再根据所选来源组合生成索引。
完成、校验和授权发布到新bucket版本是独立步骤。当前旧任务仍使用旧实现，不会生成这些独立索引。

```bash
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --prepare-only --datasets <来源名...>
python -m scripts.data.vqa.deduplicate --catalog deployment/5090/configs/v0_bucket_dataset_info.json \
  --cache-dir <持久化JFS索引目录> --output <新JFS目录>/dedup.sqlite --datasets <训练来源名...>
```

不指定 `--datasets` 时选择整个catalog；指定时名称和顺序与训练配置 `train_datasets` 一致。
组合索引按来源选择变化重建，不重复读取已缓存来源的图片；来源配置或完成标记变化时重新准备该来源。
旧的24源索引未生成：队列在等待ALLaVA时遇到转换失败而退出；不把旧的ABC轨迹任务缓存当作图文去重索引。
以前10源H20配置未设置图文跨源去重索引；原有LMDB和ABC轨迹任务索引仍在bucket，可继续复用各自功能。
短测索引不能冒充全集索引。

ALLaVA LAION的Caption/Instruct各468,670行，原桶10个ZIP共484,530个成员；
标注引用的 `99997.jpeg`、`99998.jpeg` 在解压目录与所有ZIP均缺失，不是本次转换删除。
官方ZIP登记大小与原桶一致，但尚未完整校验官方内容，不能据此断言官方也缺图。
按标注原始URL定向恢复两图返回HTTP403。ALLaVA LAION转换对缺图和无法解码的图静默跳过，
连同该行所有标注一并排除；收据记录路径、行数和标注数，不回源替换图。
其他数据源的损坏图片仍报错，其他读取错误不会被当作坏图吞掉。
此前散图 `allava_laion/images/40965063.jpeg` 无法解码；历史快照没有全集验收记录，不据此判断当前转换状态。
上述 20 入口配方选 ALLaVA VFLAN Caption，不含 Instruct；共享原桶只读。

## 读取规则与参考缺口

训练只读bucket LMDB，启动加载来源/索引，媒体按需读取；不复制图片到本地临时库。
按JUICE-Code-pre使用128/12、EOS、短边bicubic resize后center crop224；不逐源扩窗。
来源等权、图文/轨迹microbatch交替不是原论文采样配方；空worker流报错，不静默换样本。
只选择单图分区；多图/视频须单独任务，不能丢图后当单图。

HWM参考 `starVLA/config/training/LDA_pretrain.yaml`、`dataloader/qwenvl_llavajson/qwen_data_config.py`
及 `dataloader/vlm_datasets.py`：COCO InternVL/REM/TextV2/GPT4o、OK-VQA、TallyQA已独立适配；
VQAv2 InternVL复用已有VQAv2，不重复注入；Karpathy全部保留validation。
ASV2、COCO negative/poetry/REM en_zh、VSR、ShareGPT4V COCO及Toloka原别名未定位，不编造路径。
RefCOCO/NLVR2为已登记可选QA；RoboVQA是视频，RoboSpatial/What'sUp仅评测；
BLIP3o60k/DALL-E3为review-only，不能擅自混入pretrain。
JUICE pretrain/SFT覆盖与缺口见 [pretrain.md](pretrain.md)，视频见 [video.md](video.md)。
