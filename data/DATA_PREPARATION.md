# 数据处理指南

新增数据统一按[接入与验收清单](README.md#新数据集接入与验收)执行。本页只说明处理工具与存储约定；数量查[处理状态](DATA_PROCESSING_STATUS.md)，路径查[来源登记](dataset_info.json)，实际训练选源查[训练台账](TRAINING_DATASETS.md)。

## 三条处理链路

| 输入 | 处理方式 |
|---|---|
| 自行下载的图文原包 | 固定版本与文件清单 → JFS下载/校验 → 原包流式转换 → 实体LMDB → 验收 → 显式选入训练 |
| 已有bucket数据 | 原位置只读 → 来源adapter → 验收；不为统一格式复制媒体或重建一套数据 |
| 轨迹 | Episode adapter → 每次训练启动检查动作、英文与边界 → 内存构造任务窗口 → 按需读取主图和动作 |

下载完成、转换完成、加载通过和训练通过是不同状态。LMDB保留完整文本与原始图片；英文、unknown token和窗口长度按每次训练使用的tokenizer检查，不持久化筛选样本池，也不展开保存数十亿轨迹任务。

## 工具职责

| 工具 | 用途与边界 |
|---|---|
| `juice_pretrain_vqa/download_pretrain.py` | 固定BLIP3o/COCO原包下载；已下载文件按清单复用 |
| `juice_pretrain_vqa/download_expansion.py` | 按固定JSON白名单下载缺失原包；不自动扩全集或转换 |
| `image_text_lmdb/plan.py`、`convert.py`、`readers.py` | 其他自下载VQA/caption的原包读取、分片转换与进度登记 |
| `image_text_lmdb/repack.py` | SAT/InfoVQA按原图数量整理、去重、冲突隔离与实体包验证 |
| `image_text_lmdb/cambrian10m.py` | 真正10M标注与全部媒体 → 内容哈希分片；不是一个巨型LMDB |
| `juice/data/lmdb_writer.py`、`juice/data/adapters/lmdb_vqa.py` | 共用四库格式、物理分片及单一逻辑来源读取；不另造来源专用训练器 |
| `trajectory_datasets/`、`trajectory_tasks/` | 来源适配与任务规则解耦；目录可读不等于动作/语言/媒体已全部验收 |

当前SAT、InfoVQA及Cambrian入口见[图文整理](image_text_lmdb/README.md)。旧Cambrian7M转换器仅保留历史数据兼容，不能用其17个来源冒充完整10M；不重新运行已经完成的旧转换。

## 存储与运行约定

- 原包、派生LMDB与报告都放自有 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/`，按登记目录复用，不重命名或再造重复数据树。
- 既有bucket只读：不覆盖、不删除、不改名，也不从bucket复制图片补齐自下载数据；获准新增时只能写全新路径。
- home/仓库只放代码、配置和精简文档。`outputs`是JFS软链接，清理前必须确认实际目标。
- 转换元数据可使用容量足够的独立 `/tmp` 或 `/dev/shm` scratch；发布前同步到JFS，验收后清理。源位置清单、下载收据和转换溯源不是训练筛选索引。
- 写入未发布的新版本目录，校验后发布完成标记；不覆盖现有完成数据，不手工伪造 `COMPLETED.json`。
- 每次恢复前核对真实PID、命令、目录和完成标记。仅状态文件、锁或旧PID不能证明任务活跃；进程还在就不再启动一套。
- 同一集合只有一个发布者。不同AI按不同来源/分片分工，由集成人维护公用writer、主登记表和训练配方。

## 必须保留的数据语义

- train、review、val/test隔离；跨集合有图像重叠时不能直接相加称为净新增量。
- SAT按原始1图/2图分库，选项答案保留内容；InfoVQA保留答案别名，冲突问题进入review。当前混训只接受单图。
- Cambrian按图片内容哈希分片，同图仍精确去重；子来源只做溯源。64是存储分片槽数，不是训练rank或I/O线程数。
- Caption与VQA独立。PixelProse的txt是原始caption，Gemini详细描述在JSON中，字段选择由reader契约决定；COCO使用明确的train图片，不能混入val。
- ABC默认英文、主视角、H16；动作按来源使用HWM契约后补零到32维，不统一裁到[-1,1]，也不预设不同来源满足 `state[t]=action[t-1]`。

## 交付与最终验收

结构验收使用真实 `checked_source`、`read_episode`、`ImageReader`；先全量核对条目和数量，再抽查图像哈希与解码。多图必须保序，坏图、缺图、冲突和排除项要有明确记录，不能静默补零。

随后用正式tokenizer与旧数据联合加载，再用正式模型和AdamW做有界GPU短训。单元测试、CPU小模型或抽样可读不能替代GPU训练验收；未做必须明确标注。

报告只留来源版本/split、原始/去重/落盘量、运行时可用量、验证结果、失败项与证据位置。原始日志留JFS；正式加入配方时更新训练台账，不自动重提、续训或修改现有集群任务。
