# AI接管指南

先读本页，再查专项文档。用户最新指令优先；接管不代表获准重启任务、提交训练、续训、改配方或清理未知数据。

## 开始前

- 仓库 `/home/users/yaoting.huang-labs/uflow`，解释器 `/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python`。项目名uflow，包名和Conda环境仍为 `juice`。
- 先看 `git status` 和当前分支，不根据旧记录猜状态；不擅自reset、clean、commit、push或覆盖未知修改。遵守作用范围内的 `AGENTS.md`。
- 核对真实PID、命令和完成标记。旧日志的Running、锁和PID不是实时证据；不重复启动同一下载、转换或迁移。
- 不创建 `.planning`；计划、进度不另造一套文件，报告和运行证据写JFS。

| 内容 | 唯一入口 |
|---|---|
| 框架、技术路线 | [README](README.md)、[技术路线](TECHNICAL_ROADMAP.md) |
| 数据接入与迁移规则 | [data/README.md](data/README.md) |
| 数据路径与处理运行记录 | [按数据集登记](data/dataset_info.json)、[处理记录入口](data/processing_info.json) |
| 处理状态、待办与实际训练选择 | [V0数据](data/TRAINING_DATASETS.md)、[轨迹处理](data/trajectory_datasets/HWM_DATASETS.md) |
| 训练与损失 | [训练手册](docs/TRAIN.md)、[损失约定](docs/MIXED_TRAINING_LOSS.md) |
| 独立评测 | [evaluation/README.md](evaluation/README.md)：仿真与VQA分目录，不把回归测试当benchmark成绩 |
| 集群与镜像 | [H20提交](training_submit/H20/README.md)、[环境说明](docs/INSTALL.md) |
| 数据加载与训练性能 | [加载优化](DATA_LOADING_OPTIMIZATION.md)、[训练性能](TRAINING_PERFORMANCE.md) |

## 存储红线

| 位置 | 约定 |
|---|---|
| `/horizon-bucket/robot_lab/`、`robot_lab2/` | 现有对象只读，不覆盖、删除、改名，不为统一格式复制已有媒体；reader不写锁或缓存 |
| 自有JFS `uflow-data/`、`uflow-training/` | 自下载/派生数据、日志、checkpoint、冻结源码和运行证据，按登记目录复用 |
| 集群 `/job_data/uflow/<唯一run_name>/` | 当前集群输出；不假定跨节点共享、任务结束后永久保留或已同步JFS |
| 本地仓库/home | 只放代码、配置和精简文档；`outputs`是JFS软链接，`juice.egg-info`是当前editable安装元数据，不能当垃圾删除 |
| `evaluation/.result/` | 评测JSON、probe和缓存统一入口，Git忽略；本机软链接到JFS，不上传GitLab，不误删有效评测结果 |

Bucket获准新增时只写新位置，不使用源端rename、覆盖、删除或 `rsync --delete`。当前迁移布局为自有用户目录下 `<dataset>/{images_01,images_02,video}/`：单图、所有>=2张的多图、明确的视频来源分别存放，不拼图、不取首图/首帧。JFS原件和旧bucket版本保留。

轨迹catalog统一使用自有 `<用户-labs>/catalog/<集合名>/<版本>/`。当前ABC和12源source YAML均固定引用bucket版本，不依赖JFS或可变latest。新版本在可写盘离线生成，校验后仅新增发布；不要对当前bucket配置运行 `prepare.py`。发布及bucket加载收据在 `processing_info.json → trajectory_inventory`，方法见轨迹README。

## 数据与后台任务

- `dataset_info.json` v2每个数据集只登记一项，JFS/bucket是位置，单图/多图/视频和train/review是分区，不是额外数据集。训练通过 `load_catalog()`兼容已有配置名称与v1快照；不直接把主表 `datasets` 当作扁平训练来源。
- 运行记录只放 `processing_info.json`。实时迁移查其 `derived_collections.bucket_dataset_lmdb_v1`；新版Cambrian查 `derived_collections.cambrian10m_image_count_v1.active_status`；其他转换查登记的 `conversion_status.json`。先确认进程，不再启动第二套。
- 当前迁移只选整套转换完成并通过短训的下载范围。旧Cambrian7M不用。PixelProse原进程继续，Long和新Cambrian由独立进程并行复制；现行总览查 `dataset_1k_training_v1.migration_status`，不要重启旧总队列或再次领取已预约目录。每套目标出现 `TRANSFER_COMPLETED.json` 才算发布完成。
- 当前D04为基础四源VQA＋单图Robo2VLM＋ABC全train，不含RoboVQA视频、新Cambrian或caption。迁移、读取通过都不等于正式模型训练通过，不自动改选源、配比或任务。
- ABC仅主视角、英文、H16；动作按来源HWM affine再补零到32维，不统一裁剪到[-1,1]，不假设所有来源满足 `state[t]=action[t-1]`。其他轨迹独立确认契约。
- 每次训练启动按实际tokenizer、英文和长度规则过滤，随后按需读图；不在每个batch重扫，不保存持久筛选索引或展开任务文件。数据数量只在状态页/登记表维护，不复制进交接文档。

## 获准提交集群时

1. 复用 `training_submit/H20/` 的24/32卡模板。模板保留 `execute=false`、`JUICE_CLUSTER_IO_CONFIRMED=0`；私有配置写JFS，明确授权后才执行。
2. 使用用户指定镜像 `docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1`，不覆盖标签、不临时升级依赖或联网装包。NCCL实际约束2.27.3，不按base标签猜版本。
3. 唯一run目录冻结源码、配置、镜像和哈希，再通过现有SDK提交。保留 `torchrun`、`WORKING_PATH`、文件描述符和缓存约定；平台已分rank时不嵌套启动另一套torchrun。
4. 只对子进程清除HTTP/HTTPS/ALL代理，避免内网OSS走外网代理；不改变下载进程环境。回执不明确时按job ID查询，不直接重提。开发机可见JFS不代表训练容器可见，SDK上传源码也不等于挂载JFS。
5. 本轮从零连续训练，不自行加100步pilot、自动续训或额外关卡。只由主节点保存，预留保存时间并确认checkpoint导出方式；实际global batch、rank和输入以运行命令为准。
6. 在训练台账登记实际选源、配比和证据。本地修改不会热更新已上传快照，不为应用文档而重启任务；5090在目标机器独立适配。

## 不要回退的训练约定

- 使用AdamW，不换SGD、缩骨干或删除模态掩盖OOM；先区分参数、优化器、EMA、梯度、激活和外部占用。
- 保留DDP `gradient_as_bucket_view`、匹配的梯度清零策略，以及独立 `PrefixStore` 进程组隔离。
- 保留 `domain_window_v1` 整步有效目标归约、V/L/A权重1/0.25/1及独立噪声时间；来源采样权重不是模态loss权重。
- 完整checkpoint含模型、AdamW和双EMA，不能为缩小文件丢训练状态。保留恢复路径的AdamW状态延迟处理，但当前任务不因此启用续训。

## 修改与清理

Reader/任务放 `juice/data/`，训练逻辑放 `juice/train/`，数据整理放 `data/`，部署放 `training_submit/`，回归测试放 `tests/`。不为一次试验复制训练器；正在运行的流水线不随意改名、搬模块或删依赖。旧目录可能仍提供当前链路的公共函数，不能只凭名称删除。

验证使用 `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .`，日志写JFS。只清理确认已结束、未被引用的调试产物；保留原包、已发布LMDB、有效测试、任务样例、性能证据和许可证。凭据不进Git、文档、镜像或日志，也不承诺令牌永不过期。
