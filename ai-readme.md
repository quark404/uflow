# AI接管指南

先读本页，再查专项文档。用户最新指令优先；接管不代表获准重启任务、提交训练、续训、改配方或清理未知数据。

## 开始前

- 仓库位置以当前 checkout 为准，不硬编码原开发机路径。项目名uflow，包名仍为 `juice`；依赖和安装见 `docs/install.md`。
- 先看 `git status` 和当前分支，不根据旧记录猜状态；不擅自reset、clean、commit、push或覆盖未知修改。遵守作用范围内的 `AGENTS.md`。
- 核对真实PID、命令和完成标记。旧日志的Running、锁和PID不是实时证据；不重复启动同一下载、转换或迁移。
- 不创建 `.planning`；计划、进度不另造一套文件，报告和运行证据写JFS。

| 内容 | 唯一入口 |
|---|---|
| 框架、技术路线 | [README](README.md)、[技术路线](docs/roadmap.md) |
| 数据接入与迁移规则 | [data/README.md](data/README.md) |
| 数据路径与处理运行记录 | [按数据集登记](data/vqa/datasets.json)、[处理记录入口](data/vqa/processing.json) |
| 处理状态、待办与实际训练选择 | [V0数据](data/vqa/README.md)、[轨迹处理](data/trajectory/README.md) |
| 训练与损失 | [训练手册](docs/train.md)、[损失约定](docs/loss.md) |
| 独立评测 | [evaluation/README.md](evaluation/README.md)：仿真与VQA分目录，不把回归测试当benchmark成绩 |
| 集群与镜像 | [H20提交](deployment/H20/README.md)、[环境说明](docs/install.md) |
| 当前5090配方、batch4096及TensorBoard | [5090提交](deployment/5090/README.md)、[图文对齐](deployment/5090/optimization/LANGUAGE_ALIGNMENT.md) |
| 数据加载与训练性能 | [加载优化](docs/loading.md)、[训练性能](docs/performance.md) |
| 日志与结果分析 | `.codex/skills/{debug,tensorboard,results-analysis}/`；产物放 `docs/.report/` |

## 存储红线

| 位置 | 约定 |
|---|---|
| `/horizon-bucket/robot_lab/`、`robot_lab2/` | 现有对象只读，不覆盖、删除、改名，不为统一格式复制已有媒体；reader不写锁或缓存 |
| 自有JFS `uflow-data/`、`uflow-training/` | 自下载/派生数据、日志、checkpoint、冻结源码和运行证据，按登记目录复用 |
| 集群输出 | 按平台配方指定；5090为 `/job_data/juice_train/<唯一run_name>/`。不假定跨节点共享、永久保留或已同步JFS |
| 本地仓库/home | 只放代码、配置和精简文档；`outputs`是JFS软链接，`juice.egg-info`是当前editable安装元数据，不能当垃圾删除 |
| `evaluation/.result/` | 评测JSON、probe和缓存统一入口，Git忽略；本机软链接到JFS，不上传GitLab，不误删有效评测结果 |

Bucket获准新增时只写新位置，不使用源端rename、覆盖、删除或 `rsync --delete`。当前迁移布局为自有用户目录下 `<dataset>/{images_01,images_02,video}/`：单图、所有>=2张的多图、明确的视频来源分别存放，不拼图、不取首图/首帧。JFS原件和旧bucket版本保留。

轨迹catalog统一使用自有 `<用户-labs>/catalog/<集合名>/<版本>/`。ABC和已发布来源配置固定引用bucket版本，不依赖JFS或可变latest。新版本在可写盘离线生成，校验后仅新增发布；不要对当前bucket配置运行 `prepare.py`。发布及加载收据在 `data/vqa/processing.json → trajectory_inventory`，方法见轨迹README。

## 数据与后台任务

- `data/vqa/datasets.json` v2每个数据集只登记一项，JFS/bucket是位置，单图/多图/视频和train/review是分区，不是额外数据集。训练通过 `load_catalog()`兼容已有配置名称与v1快照；不直接把主表 `datasets` 当作扁平训练来源。Caption代码与说明统一归VQA，监督类型不改。
- 运行记录在 `data/vqa/processing.json`。实时迁移查其 `derived_collections.bucket_dataset_lmdb_v1`；新版Cambrian查 `derived_collections.cambrian10m_image_count_v1.active_status`；其他转换查登记的 `conversion_status.json`。先确认进程，不再启动第二套。
- 当前迁移只选整套转换完成并通过短训的下载范围。旧Cambrian7M不用。PixelProse原进程继续，Long和新Cambrian由独立进程并行复制；现行总览查 `dataset_1k_training_v1.migration_status`，不要重启旧总队列或再次领取已预约目录。每套目标出现 `TRANSFER_COMPLETED.json` 才算发布完成。
- 当前5090 V0为十源全量VQA＋caption＋ABC全train、五种轨迹任务；实际来源以提交冻结配置为准，旧D04不代表当前配方。迁移、读取通过不等于正式模型训练通过。
- ABC仅主视角、英文、H16；动作按来源HWM affine再补零到32维，不统一裁剪到[-1,1]，不假设所有来源满足 `state[t]=action[t-1]`。其他轨迹独立确认契约。
- 图文流式读取并按实际tokenizer过滤；ABC读取已发布的离线任务索引，不在训练时重建或写回bucket，不在每个batch重扫。数据数量只在状态页/登记表维护。

## 获准提交集群时

1. 5090复用 `deployment/5090/v0_cluster_smoke.py`，H20复用其独立模板；不要交叉套用拓扑、镜像或存储配置。明确授权后才提交。
2. 使用对应平台已验证镜像，不覆盖标签、不临时升级依赖或联网装包；镜像及依赖约束见该平台手册。
3. 唯一run目录冻结源码、配置、镜像和哈希，再通过现有SDK提交。保留 `torchrun`、`WORKING_PATH`、文件描述符和缓存约定；平台已分rank时不嵌套启动另一套torchrun。
4. 只对子进程清除HTTP/HTTPS/ALL代理，避免内网OSS走外网代理；不改变下载进程环境。回执不明确时按job ID查询，不直接重提。开发机可见JFS不代表训练容器可见，SDK上传源码也不等于挂载JFS。
5. 本轮从零连续训练，不自行加100步pilot、自动续训或额外关卡。只由主节点保存，预留保存时间并确认checkpoint导出方式；实际global batch、rank和输入以运行命令为准。
6. 保存提交回执、实际选源、配比和冻结源码。本地修改不会热更新已上传快照，不为应用文档而重启任务。

## 不要回退的训练约定

- 使用AdamW，不换SGD、缩骨干或删除模态掩盖OOM；先区分参数、优化器、EMA、梯度、激活和外部占用。
- 保留DDP `gradient_as_bucket_view`、匹配的梯度清零策略，以及独立 `PrefixStore` 进程组隔离。
- 保留 `domain_window_v1` 整步有效目标归约、V/L/A权重1/0.25/1及独立噪声时间；来源采样权重不是模态loss权重。
- 完整checkpoint含模型、AdamW和双EMA，不能为缩小文件丢训练状态。保留恢复路径的AdamW状态延迟处理，但当前任务不因此启用续训。
- 新训练开启TensorBoard和固定留出验证，默认每1,000步检查；正式入口拒绝关闭二者。
  任务抽样配比见`docs/train.md`，与模态loss权重分开；改micro同步核对global batch。

## 修改与清理

工程分工见 [工程布局](docs/layout.md)：模型放 `juice/model/`，Reader/任务放
`juice/dataloader/`，训练逻辑放 `juice/training/`，下载转换工具放 `scripts/data/`；
`data/` 只存登记、配置和文档，部署放 `deployment/`，测试按被测模块分类。
不为一次试验复制训练器；不修改运行中的冻结快照或其依赖。

验证使用 `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .`，日志写JFS。只清理确认已结束、未被引用的调试产物；保留原包、已发布LMDB、有效测试、任务样例、性能证据和许可证。凭据不进Git、文档、镜像或日志，也不承诺令牌永不过期。
