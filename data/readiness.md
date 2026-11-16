# 图文与 RoboTwin Pretrain 就绪情况

核查日期：2026-11-16。这里以现有 5090 全量配方的**单图训练入口**为口径，不把物理分片算成数据集。
原配方有 24 个入口；当前预训练配方选 21 个：14 个 VQA、7 个 caption，约 6,710 万原生监督候选，
未经跨源去重和 128/12 训练过滤，不能当作可训练样本数。
COCOTextV2 GPT4o 有效量过少，不用于 pretrain；RoboPoint 当前短答案协议下抽样全部被过滤，暂不用于 pretrain；
ALLaVA LAION 尚未转换，暂不纳入。登记和原始数据均保留。

**当前不能称 21 源正式混训已就绪**：匹配该配方的跨源去重索引正在用 16 个进程准备，固定验证也需要跨源隔离。
并行版与串行版的去重结果已用 VQA 和 caption 样本核对；首 1 万条耗时 11.8 秒，
但对应数据已被旧任务读入缓存，不能与串行冷读的 58 分钟直接比较或据此估算全量时间。
历史 21 图文源加 19 轨迹源已完成数据准备，但训练在第 1 步前因 `/.triton` 权限失败，不是训练通过。

## 图文逐源

下表“已登记”表示现有登记或发布收据指向 bucket LMDB，不表示本次已完整读取或完成训练验收；
所有行还共同受上面的去重、验证和真实混训验收限制。样本量为已有记录中的原生候选或已转换监督对。

| 来源 | 类型 | 规模 | 当前状态 / 待处理 |
|---|---|---:|---|
| VQAv2 | VQA | 443,757 | 已登记 |
| GQA Balanced | VQA | 943,000 | 已登记 |
| TextVQA | VQA | 34,602 | 已登记 |
| A-OKVQA | VQA | 17,055 | 已登记 |
| Robo2VLM | VQA | 678,034 | 已登记，不是视频 RoboVQA |
| Cambrian10M | VQA | 9,198,997 | 新版 65 片已登记，需跨源去重 |
| SAT | VQA | 151,036 | 单图分区已登记，多图不进入本配方 |
| InfoVQA | VQA | 23,934 | 单图 train 已登记，review 不进入训练 |
| Docmatix | VQA | 870,866 | 单图已登记 |
| RoboPoint | VQA | 666,578 | 暂不进入 pretrain；128/12 随机抽样 128 图、171 对全部被过滤，待单独设计长答案方案；并非全库为零 |
| VisualWebInstruct | VQA | 80,092 | 单图已登记 |
| COCO REM | VQA | 650,332 | 已发布 |
| COCOTextV2 | VQA | 16,210 | 已发布 |
| COCOTextV2 GPT4o | VQA | 90 | 128/12 下仅 5 条有效，过少，不用于 pretrain |
| OK-VQA | VQA | 9,007 | 已发布 |
| TallyQA COCO | VQA | 135,556 | 已发布 |
| BLIP3o Long | Caption | 29,202,153 | 单图已登记 |
| BLIP3o Short | Caption | 4,766,690 | 单图已登记 |
| JourneyDB | Caption | 4,107,734 | 单图已登记 |
| COCO train2014 | Caption | 413,986 | 单图已登记 |
| PixelProse | Caption | 15,054,414 | 单图已登记 |
| ALLaVA LAION | Caption | 468,670 原始行 | 未完成转换：散图损坏；同源 ZIP 对应原图可解码，回源修复已单图验证，全集待继续 |
| ALLaVA VFLAN | Caption | 194,976 | 已发布，单图读取检查通过；与 LAION 分开统计 |
| COCO InternVL | Caption | 108,265 | 已发布 |

COCO Karpathy 的 567 条是 validation-only，不算训练入口。目录与历史收据见
[`vqa/README.md`](vqa/README.md)、`vqa/datasets.json` 和 `vqa/progress.yaml`。
本次只读检查结果：其他 22 个数据集检查通过，ALLaVA 因未发布的 LAION 分区缺失失败；
VFLAN 分区另做单图读取通过。日志在 JFS `uflow-data/development/readiness-20261116-h20-gpu6/vqa-check.log`；
检查每源完成标记并有限抽样，不代表全媒体通过，也不代表该源已实际参与训练。

### 以前的十源训练

VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM、Cambrian10M、BLIP3o Long、
BLIP3o Short、JourneyDB、COCO2014 caption 的 bucket LMDB 均仍在，当前 21 源配方继续使用。
11 月 11 日的 4 卡 1B 混训日志记录这十源并跑到 200 step；其冻结配置没有图文跨源去重索引。
当时 bucket 里的 `trajectory_task_cache/abc130k_full_five_tasks_20261107` 是 ABC 轨迹任务缓存，
可用于匹配的 ABC 配方，但不是图文去重结果。21 源的新索引要扫描所有选中来源，旧轨迹缓存不能代替它。
十源冻结配置与日志在 JFS `uflow-training/2026-11-11/final_1b_4h20_154336_594332/results/micro64_accum4_200_bucket/`。

## 轨迹逐源

RoboTwin pretrain 有 19 个去除包+UUID别名后的来源，348,323 条 catalog 轨迹。
下面数字为固定留出 100 条后的**训练集有效帧拟合轨迹数**，合计 348,223；
不代表所有图像已验收。各来源均有一次真实轨迹 EEF8 读取检查，逐源 XYZ 统计已发布并核验文件哈希。

| 来源 | 训练轨迹 | 来源 | 训练轨迹 |
|---|---:|---|---:|
| challenge | 1,588 | challenge_finetune | 100 |
| challenge_self_collect | 149 | horizon_beijing | 65,585 |
| horizon_beijing_piper_x | 49,957 | horizon_shanghai | 9,939 |
| horizon_shanghai_fold_clothes | 23,962 | agilex | 15,185 |
| robotwin1_0 | 1,699 | table30v2_aloha | 10,548 |
| interna1_agile_split_aloha | 66,075 | horizon_pnp | 4,313 |
| horizon_shanghai_lowcam | 1,487 | horizon_shanghai_highcam | 3,051 |
| horizon_shanghai_piper_x | 7,845 | horizon_giga_piper | 9,702 |
| horizon_giga_piper_x | 26,606 | horizon_agilex_piper | 33,092 |
| horizon_wuwen_piper_x | 17,340 | — | — |

lowcam/highcam 为去除其他来源重复后的净贡献；`horizon_grasp_anything` 是北京数据别名，不重复加入。
固定训练帧拟合的 EEF8 XYZ 表位于 `trajectory/normalization/progress.yaml` 所列 bucket 版本，
以 seed 4242 留出 100 条整轨迹。实际启动须沿用该划分并检查 catalog/URDF 和验证身份。
关节使用各源 HWM 表、EEF8 使用对应源/左右臂 XYZ min-max + 单位四元数 + 本源夹爪参数；
这不是说 HWM 原本提供了这套 XYZ min-max。真机坐标语义、全媒体和正式训练仍须验收。

历史完整任务准备生成 1,207,507,432 个候选滑窗，其中 policy 240,448,781、
goal 245,670,645、world model 240,448,781、joint VA 240,448,781、
无语言 world model 240,490,444；这是五任务窗口数量，不是独立轨迹或训练步数。

## 6 号 H20 准备

- 2026-11-16：19 源全量短训在任务准备阶段按要求停止，未完成训练验收。现使用 32 CPU rank × 16 I/O 线程离线构造逐来源任务索引，输出和日志在 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/trajectory/task_indexes/robotwin_pretrain_eef8_20261116T193623/`；完成后仍需验证并发布到 bucket。
- 物理 GPU 6 曾检查为空闲，是否能运行 1B 全量混训、以及 micro 上限，必须实际测试；不能把 5090 结果当 H20 结论。
- H20 `train_robotwin2.py --mixed-vqa` 接入当前 21 源图文配置和 RoboTwin 配方；纯轨迹默认不变。旧 H20 ABC 配方为 10 个图文来源。
- 2026-11-16 原 24 源单卡配方 `--prepare-only` 通过：19 轨迹源 catalog 哈希及统计与契约核对通过，配置为 EEF8/no-state、micro64/accum2、global batch 128；未加载图文全量、未起训、未测显存。调整为 21 源后需重新验收。
- 当前 21 源索引先写 JFS，完成并校验后才可按规范发布到新 bucket 版本；在此之前不能视为全量混训就绪。LAION 转换后若重新加入，需生成匹配新配方的索引。
- RoboPoint 待长答案方案验证后再评估是否引入；GPT4o 因可用数据过少不用于 pretrain。
- 保持 TensorBoard、固定验证、可写 Triton 缓存和输出目录；先小步检查有限 loss、验证及 checkpoint，再确认全量运行。
- 准备 rank 是 CPU 进程，不是 GPU 数；具体 rank×I/O、batch、显存和启动耗时由本机资源与实际测试决定。

其他服务器可能正在工作。本机查不到进程不等于远端没有任务；跨机状态未确认时不覆盖或重复发布。

RoboPoint 抽样为 seed 4242、2 个成员中随机 128 图，只读取标注、不读取图片；
训练 tokenizer 实测 `answer_window_filtered=167`、`text_canvas_filtered=4`。
这说明障碍主要是答案长度，不代表全库无有效样本。处理方向是先分析答案长度及标注类型，
再明确是否为该源制定可复现的长答案任务/窗口协议，不能只调高窗口就声称与原训练一致。
