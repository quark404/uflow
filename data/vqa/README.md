# 图文数据集

来源与bucket路径在 `datasets.json`，转换目标在 `conversion.yaml`，当前处理状态在
[progress.yaml](progress.yaml)。默认配方为 `deployment/5090/configs/v0_bucket_dataset_info.json`：
**24个训练入口；Karpathy单独保存为validation，不进入训练。注册完成不等于全量验收完成。**

新增数据在自有JFS完整转换为LMDB，再校验、发布到自有bucket新版本。
原生文本/图片全量保存；128文本槽、12答案窗只在reader筛选，不能提前删掉原始长文本。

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
| RoboPoint | QA | 666,578 | images_01/train |
| VisualWebInstruct | QA | 80,092 | images_01/train |
| BLIP3o Long | Caption | 29,202,153 | images_01/train |
| BLIP3o Short | Caption | 4,766,690 | images_01/train |
| JourneyDB | Caption | 4,107,734 | images_01/train |
| COCO train2014 | Caption | 413,986 | images_01/train |
| PixelProse | Caption | 15,054,414 | images_01/train |
| ALLaVA LAION | Caption | 468,670原始行 | 缺图样本静默跳过，待转换 |
| ALLaVA VFLAN | Caption | 194,976 | bucket LMDB已发布，152,521图 |
| COCO InternVL | Caption | 108,265 | 新bucket LMDB，108,260图 |
| COCO Karpathy | Caption | 567 | validation-only，113图 |
| COCO REM | QA | 650,332 | 新bucket LMDB，117,305图 |
| COCOTextV2 | QA | 16,210 | 新bucket LMDB，16,210图 |
| COCOTextV2 GPT4o | QA | 90 | 新bucket LMDB；128/12有效5条 |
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
| 全集隔离 | 原生监督精确去重索引、固定验证图片跨库排除 | 新24来源全集索引待生成 |
| 联合训练 | 全图文+19轨迹，无OOM、验证/保存/TensorBoard正常 | micro8子集200步通过；全集500步未启动 |

去重入口 `scripts/data/vqa/deduplicate.py` 以解码RGB+监督类型+原生问题/答案判重；
不同编码但相同RGB可识别，近似图片/语义近义句不属于精确重复。Cambrian聚合源排在独立源之后。
固定留出按图片，关联图片的全部QA/caption从训练排除；不混review/evaluation分区。
只写独立索引，不改LMDB；新全集索引为自有bucket
`juice_artifacts/vqa_extended/v2_lmdb_20261115/dedup.sqlite`，缺失或配方不符时不启动全量训练。
转换/发布/索引入口集中在 `deployment/5090/prepare_image_text.sh`；已发布来源按匹配收据复用，
失败转换不会被静默跳过。短测索引不能冒充全集索引。

ALLaVA LAION的Caption/Instruct各468,670行，原桶10个ZIP共484,530个成员；
标注引用的 `99997.jpeg`、`99998.jpeg` 在解压目录与所有ZIP均缺失，不是本次转换删除。
官方ZIP登记大小与原桶一致，但尚未完整校验官方内容，不能据此断言官方也缺图。
按标注原始URL定向恢复两图返回HTTP403。LLaVA格式图文LMDB转换时，对所有找不到图片的样本静默跳过，
不使用替代图；收据记录缺图路径和对应的排除样本数。其他读取或解码错误仍报错。
后续处理其Instruct标注时也按此规则。
目前训练配方接入的是ALLaVA Caption，Instruct尚未转换或纳入训练；共享原桶只读。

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
