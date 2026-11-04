# 数据处理入口

本目录只放来源登记、处理工具和任务规则。原包、LMDB、缓存、日志、报告与checkpoint不放代码仓库。

## 去哪里查

| 问题 | 入口 |
|---|---|
| 有哪些数据、规模与领域 | [项目数据总览](../README.md#数据概况汇报口径) |
| 按数据集查看路径与可读分区 | [dataset_info.json](dataset_info.json) |
| 下载/转换/迁移的状态文件和运行证据 | [processing_info.json](processing_info.json) |
| 处理到哪一步、接下来做什么 | [处理状态与待办](DATA_PROCESSING_STATUS.md) |
| 每版训练实际选了哪些数据及比例 | [训练数据台账](TRAINING_DATASETS.md) |
| JUICE Stage 1有哪些来源、还缺什么 | [Pretrain数据复用](JUICE_PRETRAIN.md) |
| Reader契约、adapter扩展与可选WebDataset | [数据接口](../docs/DATA.md)、[加载策略](LOADING.md) |
| 全量准备如何提速 | [加载优化](../DATA_LOADING_OPTIMIZATION.md) |
| 本轮新增12个轨迹来源如何加载 | [HWM选源与任务入口](trajectory_datasets/README.md#本轮扩展12个hwm来源) |
| 轨迹catalog存放与版本发布 | [Catalog版本发布](trajectory_datasets/README.md#catalog版本发布) |

**下载完成、转换完成、加载通过、训练通过是四个阶段，不能混称。** QA、图片组、caption、轨迹、任务窗口分别统计；JFS与bucket副本不算两份新增数据，跨集合未去重时不合计为唯一训练量。

## 登记表如何读

`dataset_info.json`按**每个数据集一项**组织，不再把历史版本、JFS副本、bucket副本各登记成一个数据集：
- `task`说明数据本身的监督类型，如VQA、caption或轨迹，不是每个数据集都具备所有类型。
- `locations`只是同一套数据的存储位置；`partitions`只保留真实存在的单图/多图/视频及train/review分区。InfoVQA的review是冲突隔离，不是另一种VQA任务。
- `reader`和 `names`供代码使用；`load_catalog()`在内存展开为原有训练配置名称，兼容旧版v1实体包，不生成额外索引文件。
- 只有collection清单的候选保留 `not_selected`，不自动展开成大量独立训练来源；清单路径存在也不代表转换、迁移或训练验收完成。

日志、PID、处理进度和审计报告放 `processing_info.json`及其JFS引用中，不再塞进数据集清单。旧Cambrian登记与完整旧表已归档，不选入当前训练；其他轨迹的来源清单继续用 `trajectory_sources.json`，不重复复制到主表。

## 存储与目录规则

- **已有bucket对象只读**：不覆盖、不删除、不改名，不为统一格式复制已有媒体；reader不在源目录写锁或缓存。
- **自下载数据留自有JFS**：固定revision、split、清单与校验收据，先查已有资产，只补缺失；不重复启动同目录下载、转换或迁移。
- **获准迁移时只写新bucket位置**：JFS原件保留；原包、评测隔离和review边界不变。路径只在来源登记和冻结清单中维护。
- **当前训练只选单图train**：多图、视频、caption和review即使迁移完成，也不会自动进入VQA＋轨迹配方。
- **轨迹清单使用自有bucket固定版本**：ABC和本轮12源从 `<自有-labs>/catalog/<集合名>/<版本>/` 读取，不回退JFS；JFS只用于离线准备与历史证据。

自有bucket用户目录下，每个数据集独立组织：

```text
<dataset>/
  images_01/<vqa或caption>/.../{train,review}/
  images_02/<vqa或caption>/.../{train,review}/
  video/<任务类型>/.../{train,review}/
```

`images_01`为单图；**`images_02`统一存所有>=2张图片的样本，不建images_03、images_04等目录**。实际图片数量与原始顺序留在元数据里，不拼图、不取首图冒充单图。视频按明确的时序标记进入 `video`，不因图片多就判断为视频，也不按帧数拆目录。

大数据可以保留容量分片，但仍是一个逻辑来源，不给每片独立训练权重。新版Cambrian使用64个内容哈希分片槽；64不是训练rank、GPU或I/O线程数。

已有数据集补充新train分区时，只写新的版本子目录，并新增统一collection引用旧片与补充片。原collection、review和迁移清单不修改，不能同时选择旧train来源和新聚合来源。Cambrian的COCO增量即采用此方式；bucket统一版本需等待所有引用成员发布完成。

## 新数据集接入与验收

| 步骤 | 要做什么 | 通过标准 |
|---|---|---|
| 1. 确认来源 | 固定版本、许可、split；核对重复与评测重叠 | 可追溯、不重下，评测不进train |
| 2. 统一格式 | 复用reader/writer；分开单图、多图、视频及VQA/caption | 保留完整图片、文本、来源与顺序 |
| 3. 数据验收 | 全量核对索引、QA、元数据与数量；抽查图片哈希和解码 | 无缺项；坏图、冲突、隔离项有明确记录 |
| 4. 联合加载 | 单图VQA使用正式 `VQAStream`、tokenizer和实际文本规则，与旧来源一起load | 每源取32–64 QA，实际覆盖并解码，形状 `[1,3,224,224]` |
| 5. 联合短训 | 获准后使用正式模型、冻结编码器和AdamW短训10–20步 | 来源实际进入训练，loss/梯度有限、参数更新，无OOM |
| 6. 正式登记 | 确认用途、来源权重、训练配置和台账 | 明确落盘量、运行时过滤量、实际训练选择 |

Caption、多图和视频需要各自明确的任务入口，不能改adapter名称强行通过单图VQA验收。CPU单测、小模型反向和旧版本训练结果不能替代新数据的正式GPU短训。

分片库通过 `collection` 引用原始成员，由同一LMDB reader在内存聚合，不给每个物理分片独立训练权重。`adapter`、`split`及可选 `media_group`决定读取分区；源清单不保存筛选后的样本索引。明确获准短训的train候选可在冻结配置中设置 `usage: train` 和 `training_approved: true`，不修改原库 `not_selected` 标记；review、validation、test仍禁止进入训练。`english_only: true`复用已有英文/unknown检查，不改变32-token答案窗口。

模型相关过滤在每次训练启动时执行，之后按需读取图片；不在每个batch重扫，也不保存训练筛选索引或展开后的海量任务文件。原始英文/分词/窗口检查拒绝不合格样本，不截断原库文本来凑数量。

交付只保留：**版本与split、落盘量及计数口径、加载结果、GPU短训结果或“未做”、报告位置、待解决问题**。报告放JFS，文档留结论，不自动提交长训、改配方或续训。

## JFS迁移到自有bucket

只选冻结清单中已完成、停止写入的实体LMDB，不重下原包或打tar。混存单图/多图的分片先在JFS按两组保真拆分，核对图片组数和QA完整覆盖原库；已是单一类别的分片直接复制，不重写。

发布采用 `rsync --inplace --ignore-existing`：直接写全新目标，避免临时文件改名，不保留不必要的属主/权限。**`--inplace`本身不防覆盖，也不保证原子发布**；禁止使用 `--delete`、`--remove-source-files`，不对已发布文件原地修补。

先复制四个 `data.mdb`，逐文件核对大小和完整SHA256，确认源未变化，再复制原始 `COMPLETED.json`。每套目录只有出现 `TRANSFER_COMPLETED.json` 才算发布完成；随后从bucket复验加载。中断文件不能因 `--ignore-existing`跳过就当作成功，不覆盖重跑同一目录。

迁移不等于训练接入；开发机读到bucket也不代表已验证集群挂载。当前冻结范围、进程和状态文件统一查 `processing_info.json` 的 `derived_collections.bucket_dataset_lmdb_v1`，不要按旧PID或日志里的Running重复启动。

## 模块与验证入口

| 模块 | 职责 |
|---|---|
| [image_text_lmdb](image_text_lmdb/README.md) | 自有图文转换、实体整理、完整Cambrian、媒体分组与bucket发布 |
| [juice_pretrain_vqa](juice_pretrain_vqa/README.md) | 原包下载和仍被复用的历史工具；旧Cambrian不选入新训练 |
| [bucket_vqa_lmdb](bucket_vqa_lmdb/README.md) | 已有bucket格式与只读抽查，不重新转存 |
| [trajectory_datasets](trajectory_datasets/README.md) | Episode来源、目录catalog、动作与英文标注契约 |
| [trajectory_tasks](trajectory_tasks/README.md) | 与来源解耦的可配置任务、内存窗口构造 |
| [example](../example/README.md) | 一条真实ABC轨迹的七类任务示例，不是全量规模 |

实体包结构验证用 `python -m data.image_text_lmdb.repack --output-root "$JFS_PACKAGE" --verify-only`；只适用于该整理器发布的完整包，不套在任意bucket目录上。它全量核对索引/QA，图片哈希和解码是抽样，不是全媒体或GPU验收。具体命令见各模块，回归测试统一放 `tests/`：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .
```
