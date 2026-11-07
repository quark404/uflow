# 当前训练数据：V0 全量 VQA + Caption

更新：2026-11-07。本文描述当前 V0，不再使用历史 D04 五源 QA 或有界 smoke 的范围。**全量指十个批准来源的全部 train 候选参与读取、过滤与采样，没有每源样本上限；不是每个 epoch 必须遍历一次，也不包含登记表中的所有扩展数据。**

## 实际选择

数据权威入口：`training_submit/5090/configs/v0_bucket_dataset_info.json`；训练入口：`training_submit/5090/configs/v0_local_4gpu_smoke.yaml`。文件名 smoke 不表示正式运行有数据上限；正式提交覆盖训练步数。

| 逻辑来源 | 监督 | 已登记规模 | Bucket 根目录 |
|---|---|---:|---|
| VQAv2 train | VQA | 与以下四源合计 2,116,448 个原始 QA | `/horizon-bucket/robot_lab2/users/jiawei03.li-labs/external_data/open_source_vqa/lmdb/20260916/vqav2` |
| GQA Balanced train | VQA | 同上 | `/horizon-bucket/robot_lab2/users/jiawei03.li-labs/external_data/open_source_vqa/lmdb/20260916/gqa_balanced` |
| TextVQA train | VQA | 同上 | `/horizon-bucket/robot_lab2/users/jiawei03.li-labs/external_data/open_source_vqa/lmdb/20260920/textvqa` |
| A-OKVQA train | VQA | 同上 | `/horizon-bucket/robot_lab2/users/jiawei03.li-labs/external_data/open_source_vqa/lmdb/20260920/aokvqa` |
| Robo2VLM train | VQA | 同上；不是 RoboVQA | `/horizon-bucket/robot_lab2/users/jiawei03.li-labs/external_data/open_source_vqa/lmdb/20260915/robo2vlm` |
| Cambrian10M train | VQA | 9,198,997 个候选 QA，65 个物理分片 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/cambrian10m/collections/train_v2_20261103_coco` |
| BLIP3o Long | Caption | 29,202,153 对 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/blip3o_long_caption` |
| BLIP3o Short | Caption | 4,766,690 对 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/blip3o_short_caption` |
| JourneyDB caption | Caption | 4,107,734 对 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/journeydb` |
| COCO train2014 caption | Caption | 413,986 对 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/coco2014` |

四组 caption 合计 **38,490,563 对**；六组 QA 原始候选合计 **11,315,445 条**。不是唯一图片数，也不是过滤后的本次接受量；当前接受数量以运行加载统计为准。Cambrian 64 片主集合与 COCO 增量 1 片是一个逻辑来源，不按分片数提高权重。增量排除 COCO val2014/val2017 图像；旧 Cambrian7M、review、多图/视频分组不重复加入 V0。

## 读取与采样

- 图文使用 `mixed_streaming_image_text=true` 的只读 LMDB 流式入口：按来源调度、有界缓冲，只为消费样本构造元信息和解码图片，不常驻几千万个 Python 样本对象。不需要复制媒体到本地或转 tar。
- 十来源等权；图文域与轨迹域按 microbatch 交替，目标各 50%。不是 JUICE-Pre 原论文配比，也不是按记录数等概率抽整个池。
- QA 条件为问题、目标为答案，answer window32、tail0，继续英文/未知 token/长度过滤。Caption 使用 `caption_joint`、`caption_t2i`、`caption_i2t` 和显式截断，不改标为 VQA。
- 图像224×224，text canvas128；worker tokenize、合并文本编码、主模型 compile、DDP gradient-as-bucket-view 保留。每训练 rank worker=4、prefetch=4；仅轨迹批量图片读取，不开启无收益的指标延迟归约组合。
- 模型、数据、已发布 catalog/cache 都从 bucket 读取。bucket 原库只读，新集合有 collection 哈希，不原位修改/改名。提交前执行：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
```

## 联合轨迹和固定验证集

当前仅使用 **ABC-130K 全 train：106,165 条轨迹**，不是全部 HWM。动作仍是 YAM 双臂14维观测关节目标 + master夹爪，`hwm_affine` 后补32维；当前训练没有切 EEF。

五个等权任务：`action_policy`、`goal_prediction`、`world_model`、`joint_va`、`world_model_no_language`（V+A→V，无语言）。H=16保留步，动作行 t+1…t+H，未来视觉 t+H一张主图。旧七任务配置仍可作为独立实验，不代表当前选择。

- P0 task cache **已提前离线生成并发布**，正式入口只读复用，不在每次启动重扫全部 episode：
  `/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/abc130k_full_five_tasks_20261107/abc-tasks-4bd2079020494ae80266bdae83d446b20d990f36aa680a4225266c00d3492f95.sqlite`。
- ABC catalog：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/abc130k/v1_20261103_7284dcf53389/`；媒体继续从 catalog 指向的 bucket 包读取。cache/catalog不是图片副本。
- seed4242固定留出1,000个图文样本和100条完整轨迹，每条轨迹每个任务一个固定窗口，共500条轨迹验证样本。训练排除留出轨迹的**全部窗口**；图文按配置 LMDB 中物理图像身份排除同图 QA/caption。
- 相同数据/配方以固定规则重建同一留出，保存 `validation_split.json`，不是每次随机换集。不同库之间尚未全局内容去重，不能声称跨所有来源完全无泄漏。
- 正式40k：micro4、accum8，validation每1k，checkpoint每5k，八个milestone保留。4卡本地batch128；8卡batch256；4×8卡batch1024，不强制batch64。

## 工具与剩余事项

| 入口 | 职责 |
|---|---|
| `data/image_text_lmdb/convert.py`、`cambrian10m.py`、`coco_qa_train.py` | 原包到新版本LMDB；保持单图/train/review及官方图像隔离 |
| `data/image_text_lmdb/media_groups.py`、`transfer.py` | 分组、校验及发布；原bucket不覆盖、不改名 |
| `data/juice_pretrain_vqa/download_pretrain.py`、`download_expansion.py` | 固定清单下载；不因文档整理重下原包 |
| `data/bucket_vqa_lmdb/inspect_sources.py`、`check_loading.py` | 有界CPU检查；不代表全集媒体或GPU吞吐验收 |
| `juice/data/adapters/lmdb_vqa.py`、`juice/train/mixed_data.py` | 只读适配、流式调度、固定验证隔离 |

V0已接通全量候选和联合实训；还需跨来源内容去重、全局评测排除和新版本固定。SAT、InfoVQA、Docmatix、PixelProse、RoboPoint、VisualWebInstruct、ALLaVA等扩展不在当前十源范围；RoboVQA多帧不当单图加入。

JUICE pretrain/SFT缺口见 [参考集合](JUICE_PRETRAIN.md)。历史计数、下载/发布收据在 `dataset_info.json`、`processing_info.json` 及其冻结输出路径，不再多份MD复制流水账。
