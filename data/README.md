# 数据导航

**数据目录存代码、配置和说明，不存训练数据。** 原始 bucket 只读；派生 LMDB、日志、检查结果、checkpoint 放 JFS。项目总览见 [README](../README.md)，整体处理链路见 [技术路线](../TECHNICAL_ROADMAP.md)。

## 想查什么

| 问题 | 唯一维护位置 |
|---|---|
| 有哪些数据，多少，什么领域？ | [项目数据总览](../README.md#数据概况汇报口径) |
| 每版训练实际选了什么？ | [训练数据版本台账](TRAINING_DATASETS.md) |
| 数据在哪里？ | [dataset_info.json](dataset_info.json)；轨迹明细由其中 `trajectory_inventory` 指向 |
| 哪些完成，接下来做什么？ | [数据 TODO](todo.md) |
| LMDB / 原文件 / WDS 如何选择？ | [存储与加载策略](LOADING.md) |
| 为什么 full load 更快了？ | [数据加载优化报告](../DATA_LOADING_OPTIMIZATION.md) |
| 如何新增来源？ | [接入规范](../docs/DATA.md) |

## 处理模块

| 目录 | 职责 |
|---|---|
| [bucket_vqa_lmdb](bucket_vqa_lmdb/README.md) | 既有 bucket VQA 格式、只读抽查与加载检查 |
| [juice_pretrain_vqa](juice_pretrain_vqa/README.md) | Cambrian 下载、LMDB 整理、caption 分离；目录名保留兼容现有命令 |
| [trajectory_datasets](trajectory_datasets/README.md) | 轨迹来源配置、源清单准备与只读审计；不构造训练任务 |
| [trajectory_tasks](trajectory_tasks/README.md) | 任务规则、配置和预览；每次训练启动在内存重新构造 |
| [example](../example/README.md) | 一条真实 ABC 轨迹的七类任务示例，不代表训练数据规模 |

可复用 adapter、Episode、任务区间和读取实现都在 `juice/data/`，本目录的脚本不复制训练器。新增规则需配套 `tests/`，不要再建逐次迭代说明文件夹。

## 三条约定

1. **库存不等于选源**：已下载、已转换、抽查通过和参与训练是四种状态。Cambrian 转换完成不会自动改变训练 YAML。
2. **源清单不等于筛选缓存**：现有 SQLite catalog 记录轨迹位置；每次训练重新过滤，不保存可复用的样本池/窗口索引。
3. **输出留 JFS**：本机 `outputs` 是指向 JFS 的忽略项软链接，Git 不会在新 checkout 自动建立它。不能把整个 `data/` 改成数据盘软链接；Conda 环境也不属于训练数据副本。
