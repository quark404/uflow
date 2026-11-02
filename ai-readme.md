# AI接管指南

更新：**2026-11-02**。先读本页，再查专项文档。用户最新指令优先；接管不代表获准重启转换、提交训练、续训、改配方或清理未知数据。

## 先确认

- 仓库为 `/home/users/yaoting.huang-labs/uflow`，当前分支操作前用Git确认，历史为 `JUICE-base`。
- 工作树有大量未提交修改，可能由其他AI产生；不能当垃圾执行 `git reset --hard`、`git clean -fd`，也不擅自commit/push/切分支。
- 解释器为 `/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python`。项目名uflow，包名和Conda环境仍为 `juice`，不要为了改名破坏导入或checkpoint。
- 先读作用范围内的 `AGENTS.md`，查看现存进程、任务、完成标记和真实命令；旧日志中的Running、PID和锁不是实时证据。

| 问题 | 入口 |
|---|---|
| 框架、技术路线 | [README](README.md)、[技术路线](TECHNICAL_ROADMAP.md) |
| 新数据处理与验收 | [数据README](data/README.md)、[处理指南](data/DATA_PREPARATION.md) |
| 路径、版本、实时进度入口 | `data/dataset_info.json`、[状态汇总](data/DATA_PROCESSING_STATUS.md)、[TODO](data/todo.md) |
| 哪版训练用了什么 | [训练数据台账](data/TRAINING_DATASETS.md) |
| 训练、损失、集群、镜像 | [训练手册](docs/TRAIN.md)、[损失约定](docs/MIXED_TRAINING_LOSS.md)、[提交说明](training_submit/H20/README.md)、[环境说明](docs/INSTALL.md) |
| 性能结论 | [加载优化](DATA_LOADING_OPTIMIZATION.md)、[训练性能](TRAINING_PERFORMANCE.md) |

## 存储红线

| 位置 | 约定 |
|---|---|
| `/horizon-bucket/robot_lab/`、`robot_lab2/` | 现有对象只读，不修改、覆盖、删除、改名，也不为统一格式复制已有媒体 |
| 自有JFS `uflow-data/` | 自下载原包、派生LMDB、数据报告；复用登记目录，不另造重复副本 |
| 自有JFS `uflow-training/` | 本地训练产物、冻结源码与提交证据；含凭据文件保持私有 |
| 集群 `/job_data/uflow/<唯一run_name>/` | 当前集群输出与checkpoint；不假定跨节点共享、任务结束后永久保留或已自动同步JFS |
| 本地仓库/home | 代码、配置、精简文档；不放原包、模型缓存和训练checkpoint |

- Bucket获准新增时，只写全新唯一目录；不使用需要源端rename、覆盖或删除的发布流程。已有授权复制ABC `catalog.sqlite` 不代表可以复制ABC媒体。
- Bucket reader不在源目录创建锁或缓存；不执行 `rsync --delete` 等批量操作。
- `outputs`是指向JFS的软链接，不能当普通目录递归删除；`juice.egg-info`是当前editable安装使用的元数据，不随手清理。
- 当前集群输入只用bucket已有数据；开发机可见JFS不代表训练容器可见。SDK上传冻结源码不等于集群挂载JFS。

## 数据与后台任务

- SAT/InfoVQA已按原图数量写实体库，当前只用单图；双图独立保留，不拼图冒充单图。真实联合加载通过不等于正式模型GPU训练通过。
- 完整Cambrian10M采用内容哈希实体分片，一个逻辑数据集，不按原始子来源拆训练源，也不合成巨型LMDB。64是存储分片槽数，不是GPU或准备rank。
- Cambrian任务看登记项 `derived_collections.cambrian10m_image_count_v1.active_status` 指向的 `ACTIVE.json`，再核对实际PID/命令。其他图文转换看相应 `conversion_status.json`；不重复启动。
- 不覆盖已发布数据。只有完整覆盖、完成标记、读回和隔离检查通过后才登记最终数量；原始行、图片、QA、caption、任务窗口不能混算。
- 每次训练启动按实际tokenizer、英文和长度约束重新过滤，然后按需读图；不在每个batch重扫，也不新增持久化筛选索引或展开任务文件。
- ABC主视角、英文、H16；动作按来源HWM affine再补零到32维，不统一裁剪到[-1,1]，不假设所有来源满足 `state[t]=action[t-1]`。其他轨迹需独立确认契约。
- 当前D04为基础四源VQA＋单图Robo2VLM＋ABC全train，不含RoboVQA视频、新Cambrian或caption。可选新任务不自动改变历史七任务配方。

## 获准提交集群时

1. 复用 `training_submit/H20/` 的24/32卡模板。模板保留 `execute=false`、`JUICE_CLUSTER_IO_CONFIRMED=0`；实际私有配置放JFS，只有明确授权后才执行。
2. 使用用户指定镜像 `docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1`，不覆盖标签、不临时升级依赖；启动只做现有runtime检查，不联网装包。NCCL实际约束2.27.3，不能按base标签猜版本。
3. 新建唯一run/submission目录，冻结源码、配置、镜像和哈希，再通过现有SDK提交。保留torchrun、`WORKING_PATH`、文件描述符及缓存约定；平台已分rank后不再嵌套启动一套torchrun。
4. 只对子进程清除HTTP/HTTPS/ALL代理，避免内网OSS走外网代理；不改变现有下载进程环境。回执不明确时先按job ID/run name查询，不能直接重提。
5. 本轮约定是从零、连续训练，不加100步pilot、自动续训或额外验收阶段。新数据接入的有界GPU短训与正式集群任务的启动策略是两件事。
6. 保存只由主节点执行；预留保存时间与磁盘空间，任务结束前确认checkpoint保留/导出方式。24卡global batch与32卡不同，以实际命令和manifest为准，不按配置文件名猜卡数。
7. 在训练台账登记实际选源、配比、预算和运行证据。本地代码修改不会热更新已上传快照，不为“应用新文档”而重启现有任务。

## 不要回退的训练约定

- 使用AdamW，不换SGD、缩骨干或删除模态来掩盖OOM；先区分参数、优化器、EMA、梯度、激活和外部占用。
- 保留DDP `gradient_as_bucket_view` 和匹配的梯度清零策略，避免重新分配整模型梯度副本。
- 保留独立 `PrefixStore` 隔离进程组生命周期；恢复路径的AdamW状态延迟处理也不随手回退，但当前任务不因此启用续训。
- 保留 `domain_window_v1` 整步有效目标归约、V/L/A权重1/0.25/1及独立噪声时间。来源采样权重与模态loss权重不是同一设置。
- 完整checkpoint含模型、AdamW和双EMA，几十GiB不等于错误；不能为变小丢掉训练状态。
- 开发机只做有界调试，长训上集群；5090在目标机器独立适配，不能直接套H20可运行结论。

## 交付与清理

可复用reader/任务放 `juice/data/`，训练逻辑放 `juice/train/`，数据整理放 `data/`，部署放 `training_submit/`；全部回归测试归 `tests/`。不为一次试验复制训练器或新增临时脚本。

验证使用 `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -t .`，日志写JFS；清理只删除确认已结束、未被引用的调试产物。原包、最终数据、有效测试、任务样例、性能证据和许可证保留。凭据不进Git、文档、镜像或日志，也不承诺访问令牌永不过期。
