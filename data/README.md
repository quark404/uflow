# 数据文档入口

本目录保存来源登记、处理工具和任务规则；媒体、LMDB、日志、checkpoint 留在 JFS／bucket，不放代码仓库。

## 先看这三页

| 问题 | 结论入口 |
|---|---|
| 数据处理好了哪些，哪些还不能训练？ | [处理结论](DATA_PROCESSING_STATUS.md) |
| Stage 1 有多少数据，与 JUICE 差多少？ | [Stage 1 结论](JUICE_PRETRAIN.md) |
| 哪个配方实际选择哪些数据？ | [训练数据选择](TRAINING_DATASETS.md) |

## 保存地址与规模

- 所有已登记来源的 JFS／bucket 地址、split、读取方式：[dataset_info.json](dataset_info.json)。
- Stage 1 独立清单：[stage1/dataset_info.json](stage1/dataset_info.json)；使用边界：[stage1/README.md](stage1/README.md)。
- 分类别库存与领域：[项目数据总览](../README.md#数据概况汇报口径)；Stage 1 精确对比：[对比报告](../paper/STAGE1_GAP.md)。
- 版本、下载／转换／迁移回执与验收报告：[processing_info.json](processing_info.json)；其他轨迹来源：[trajectory_sources.json](trajectory_sources.json)。
- 历史提交、运行结果和冻结证据路径：[历史训练台账](TRAINING_HISTORY.md)。历史 Running／待迁移描述只按原日期理解。

自有存储根目录：

```text
JFS:    /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/
bucket: /horizon-bucket/robot_lab/users/yaoting.huang-labs/
```

路径以登记表和冻结清单为准，不从根目录猜具体分区。`dataset_info.json` 按逻辑数据集登记；`locations` 是副本位置，`partitions` 是实际分区，`names` 是训练名称，不是新增数据集。

## 计数与训练准入

- 下载完成、转换完成、加载通过、GPU 短训通过、全量训练通过是不同阶段。
- QA、caption、图片组、轨迹、任务窗口分别统计；JFS／bucket 副本不算两份，未去重库存不称唯一总量。
- 登记或迁移完成不自动进入训练。图文混训、Stage 1、轨迹扩展各自显式选源；validation／test／review 不进 train。
- 模型相关过滤在起训时执行，图片按需读取，不保存筛选样本索引。Stage 1 的显式 caption 截断不修改原库文本，不套用到 VQA 长答案。
- 物理分片不是独立来源权重；不同时选旧 train 和包含它的新聚合 collection。

## 存储与目录规则

已有 bucket 对象只读，不覆盖、删除、改名，不在源目录写锁或缓存。自下载原件留自有 JFS；获准迁移只写新版本位置，保留原清单与评测隔离。

每个数据集按 `<dataset>/{images_01,images_02,video}/<任务>/<版本或分片>/<split>/` 组织：`images_01` 是单图，`images_02` 统一表示所有至少两张图，视频保留时序。不取首图、拼图或按帧数伪装单图；已有历史布局不改写。

## 新数据集接入与验收

固定来源版本、许可和 split → 保真转换 → 数量／索引／标注核验及媒体抽查 → 正式 reader 联合加载 → 获准 GPU 短训 → 显式配方登记。每阶段记录范围、计数口径、结果、报告位置和未解决问题。

Caption、多图、视频、轨迹使用各自任务入口，不能改 adapter 名称冒充 VQA。CPU 检查、小模型反向、旧版本结果不替代新数据 GPU 验收；有界短测不代表全量曝光或收敛。

## JFS迁移到自有bucket

只迁移停止写入且完成的冻结实体包，目标必须是新位置。核对四个 `data.mdb` 的大小与完整 SHA256，再发布原 `COMPLETED.json` 和整套 `TRANSFER_COMPLETED.json`，最后复验 bucket 加载。

`rsync --inplace --ignore-existing` 不提供原子发布或自动防覆盖；中断文件不能因被跳过就标成功。禁止 `--delete`、`--remove-source-files`，不对已发布目录原地修补；开发机加载不代表集群挂载验收。

## 技术文档

| 入口 | 唯一职责 |
|---|---|
| [加载策略](LOADING.md)、[数据接口](../docs/DATA.md) | 物理格式、reader 和性能边界 |
| [图文工具](image_text_lmdb/README.md) | 转换、媒体分组、Cambrian 增量和发布命令 |
| [原生 VQA](bucket_vqa_lmdb/README.md) | 只读 LMDB 契约与 CPU 检查 |
| [原包兼容工具](juice_pretrain_vqa/README.md) | 下载和历史工具兼容 |
| [轨迹数据层](trajectory_datasets/README.md) | 来源、catalog、动作及语言契约 |
| [RoboTwin 2 机械臂统计](trajectory_datasets/ROBOTWIN2.md) | 五种机器人版本、同家族候选和新增数据线索 |
| [轨迹任务](trajectory_tasks/README.md)、[示例](../example/README.md) | 任务定义、窗口与真实样例 |

结论页不追加 PID、逐次重试或后台线程说明；技术模块保留必要命令，历史运行与冻结路径保留原样。5090 专属提交设置和实验说明放 `../submit_config/5090/`。
