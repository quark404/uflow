# uflow 训练手册

当前主线是 **VQA＋ABC 轨迹混训**，统一使用 `scripts.train.train → juice.train.trainer.train`。集群入口只增加资源检查与预算控制，不另写训练循环。框架与优化路线见 [技术路线](../TECHNICAL_ROADMAP.md)。

## 选择入口

| 用途 | 配置 / 文档 | 边界 |
|---|---|---|
| 本地功能 debug | `configs/vla/mixed_vqa_abc130k_debug.yaml` | 小模型、有界数据、2 步；不是完整模型性能测试 |
| 完整模型 32 卡配方 | `configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml` | micro4 / accum4 / global512；真实集群性能待验收 |
| H20集群提交 | [集群手册](../training_submit/H20/README.md) | 3×8 / 4×8 H20，从零连续训练，无pilot或自动续训 |
| 换机器前配置预检 | `scripts.train.train --dry-run --world-size N` | 不读数据、不加载权重、不启动 CUDA；不是硬件验收 |
| 特征缓存 / 可选动作接口 | [动作手册](ACTION_INTERFACES.md) | 独立实验分支，不自动接入原始轨迹混训 |

数据选择与运行版本以 [训练数据台账](../data/TRAINING_DATASETS.md) 为准；`data/dataset_info.json` 只是来源登记，新增登记不会自动增加训练数据。

## 启动前检查

1. 按 [安装说明](INSTALL.md) 准备 `juice` 环境与本地冻结编码器。
2. 确认 bucket 输入只读；开发机输出用 JFS，当前 H20 集群输出用 `/job_data/uflow`，checkpoint 和缓存不回退到 home。
3. 确认来源、预算、任务、动作参数和采样比例；归一化 `deferred` 的来源不能训练。
4. 检查 `batch_size = micro_batch_size × grad_accum_steps × world_size`。准备 I/O 线程与 DataLoader workers 不是同一参数。
5. 本地只做短时 debug；完整模型或集群长训须经过对应门槛，不直接运行示例占位配方。

## 本地有界调试

以下命令只测试功能，显式限制输出位置和步数；执行前确认所选 GPU 可用：

```bash
conda activate juice
python -m scripts.train.train \
  --config configs/vla/mixed_vqa_abc130k_debug.yaml \
  --set output_dir=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training \
        run_name=mixed_functional_debug \
  --max-steps 2
```

普通多卡入口使用 `torchrun --nproc_per_node ... -m scripts.train.train`，同时对齐 global batch。命令行 `--set KEY=VALUE` 按 YAML 解析，重复 key 以后者为准，显式 `null` 会清空原配置值。三个训练配置共用同一个 YAML 读取器，未知 key 和非法映射直接报错；batch 与实际 world size 在读取 checkpoint、全量数据和初始化 CUDA 之前核对。

完整配方在本地四卡短测时固定 4 rank×16 I/O、micro4 / accum4 / global64；集群为 32 rank×16 I/O、global512。复用现有进程先准备、再训练，不增加 CPU→GPU 进程交接入口。`JUICE_MIN_FREE_GPU_GIB` 是可选的分配前空闲显存检查，默认关闭；按目标机器设置，不能照搬 H20 阈值，也不代表 GPU 预留。运行源码、配置和日志应冻结到 JFS。

## 迁移到 5090 等新机器

**同一份训练代码，不复制 5090 专用训练器。** `training_submit/H20/mixed_h20.py` 的四节点 H20 检查只属于该集群配方，不能为了跑其他卡删除它；新机器使用通用 `scripts.train.train` 入口。

先在 CPU 上查看完整配方的参数量、batch 和每卡状态内存下限，例如计划使用 8 卡：

```bash
python -m scripts.train.train \
  --config configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml \
  --dry-run --world-size 8 --set batch_size=128
```

当前完整骨干的未分片训练状态下限约 **69.6 GiB/卡**，不含编码器、激活和通信缓冲；降低 micro 不会降低这部分状态大小。`--dry-run` 只检查配置和连续动作模型结构，不验证硬件、数据或 checkpoint 兼容性。

**5090 适配在目标开发机另行开展，本次只整理仓库，不新增分片实现或未经验证的硬件配方。** 模型目录、数据登记、显存和 JFS 输出须在新机器重新确认。

## VQA＋ABC混训：启动时筛选

每次启动/恢复均重新准备数据，不读取之前保存的筛选样本池：

```text
配置与动作契约检查
  → CPU/Gloo 多 rank 协作读取 VQA / 轨迹候选
  → 英文、unknown token、长度、动作和时间边界过滤
  → 汇合内存样本与紧凑任务区间，核对各 rank 一致性
  → 释放准备阶段资源
  → CUDA/NCCL、冻结编码器、MM-RiT、AdamW / EMA
  → worker 按需解码与预取，进入训练
```

既有 SQLite catalog 是源轨迹清单，不是过滤结果缓存。图片只在采样时解码；准备通过不等于全部图像已验收。

`vqa_compact_index` 默认关闭；设为 `true` 时，混训在筛选和留出之后只为训练 VQA 构建内存紧凑索引，验证集仍保留原始记录，不写入数据源。该选项尚未完成全量或 GPU 性能验收，转换阶段会同时持有新旧数据，不能保证降低启动峰值。

32 卡配方选择 **32 个 rank×每 rank 16 个准备 I/O 线程**，每节点 8×16，训练 `num_workers=2`。ABC 单机全量端到端实测约 6 分 55 秒，不包括 VQA、模型初始化或四节点验收。技术细节只在 [数据加载报告](../DATA_LOADING_OPTIMIZATION.md) 维护。

## 单步训练与损失

一个 step 是一次 optimizer 更新，包含所有累积 microbatch。当前混训交替 VQA / 轨迹域，使用完整 V/L/A 模型、fused AdamW、双 EMA、BF16 计算和 FP32 状态。

`domain_window_v1` 在整步内按域、模态统计有效目标分母；CPU 先准备 mask，GPU 逐 micro 编码和反向，不持有整步计算图。DDP bucket-view 下原地清零梯度，避免重复分配。公式见 [混训损失](MIXED_TRAINING_LOSS.md)，性能和 OOM 根因见 [训练性能报告](../TRAINING_PERFORMANCE.md)。

## 训练中验证

完整混训配方设置 `validation_every: 1000`。每次启动完成数据过滤后，在内存中随机留出 **1,000 条 VQA QA、100 条有效完整轨迹**，先从训练池移除，再启动训练。各 rank 使用相同划分；单次运行中不重新抽样。`validation_seed` 默认使用训练 `seed`，相同种子和数据可复现划分，换种子可重新抽取；不受恢复 step 影响。兼容配置默认 `validation_every: 0`，不启用验证；数据不足直接报错，不偷偷缩小验证集。

- **轨迹隔离**：100 条轨迹的所有帧、窗口、任务都不参与训练。验证在每条轨迹的每种可用任务中固定随机取一个窗口；当前七任务最多 700 个窗口，不遍历全部帧。实际数量写入划分清单。
- **VQA 隔离**：按 QA 身份排除 1,000 条样本；不保证同一图像的其他问题也被排除，不等同于图像级泛化评测。
- **不参与更新**：使用当前模型的 `eval()` / `no_grad()` 前向，不做 backward、AdamW 或 EMA 更新；恢复训练模式和训练 RNG。验证噪声与时间采样固定，便于比较 loss 变化。
- **读取与归约**：独立持久 CPU worker 在 CUDA 前启动；各 rank 无重复切分、不补齐、不丢尾批。有效目标误差与分母全局汇总，按原域比例和模态权重组合 loss。
- **日志与审计**：`validation_split.json` 保存当次划分，`validation.jsonl` 保存验证曲线和耗时；清单不是下次启动的过滤缓存。`sec_per_step` 排除验证时间，总墙钟包含验证。

本机完整模型四卡已通过 **100 step、每 10 step 验证**；耗时、显存和证据统一见 [性能报告](../TRAINING_PERFORMANCE.md#固定验证集开销)。实现位于 `juice/train/validation.py`，与 `evaluation/` 的 benchmark 分离。

## TensorBoard 可视化

完整混训配方启用 `tensorboard: true`，兼容配置默认关闭。它把现有 JSON 指标同时写为事件文件，不增加前向、验证次数或分布式通信，仅全局 rank 0 写入。

| 配置 / 指标 | 约定 |
|---|---|
| 日志位置 | `tensorboard_dir` 优先于环境变量 `TENSORBOARD_DIR`，均作为根目录并追加 `run_name`；均未设置时为 `<output_dir>/<run_name>/tensorboard` |
| `train/*` | 总 loss、VQA / 轨迹 loss、模态和任务 loss，与训练 JSON 同频率 |
| `validation/*` | 当前混训配方仅展示 12 条：总 loss、两个分域 loss、三个模态 loss、四个轨迹任务 loss、真实动作维度 loss、验证耗时；频率由 `validation_every` 决定 |
| `optim/*`、`performance/*`、`memory/*` | 学习率、梯度范数、单步时间、吞吐和峰值显存 |

本地安装可选依赖 `python -m pip install -e '.[train,tensorboard]'`，再运行 `tensorboard --logdir <JFS运行目录>/tensorboard`；若显式设置日志根目录，使用对应的实际目录。同一条记录的标量合并为一个事件，后台每 30 秒刷新；首个训练点、每次验证和退出时主动刷新。不记录计算图、直方图或图片，不增加前向和通信。

验证模态曲线直接命名为 `validation/loss_V`、`validation/loss_L`、`validation/loss_A`，不加 VQA/trajectory 前缀。它们分别取轨迹的 `loss_target_V`、VQA 的 `loss_target_L`、轨迹的 `loss_target_A`，均为未加模态权重的有效目标误差，不把另一域无对应目标的零值混入。样本计数、采样时间、padding 和任务×模态诊断仍完整保存在 `validation.jsonl`，只从 TensorBoard 面板移除；已有事件文件不会被改写。

**集群参考 HWM：容器写 `/job_tboard/<run_name>/`**，24 / 32 卡模板已设置 `TENSORBOARD_DIR=/job_tboard`。网页显示的 `/cpfs/plat_gpu/platform/tensorboard/<job_id>` 是平台侧目录，不应在开发机上创建它，也不要把 job ID 写死进配置。需在实际容器核实 `/job_tboard` 挂载与网页目录对应；本机不能验证平台挂载。

**尚需发布新镜像并做集群验收**：现用 `uflow-h20-20261030-1` 缺少 TensorBoard。Dockerfile 已补充依赖和导入检查，但尚未发布新标签；禁止覆盖旧标签或在训练节点在线安装。启用但缺包会在全量准备前报错，旧任务不会自动获得功能。

出现 `No dashboards are active` 时，先确认日志出现 `tensorboard_ready` 及实际目录，再核对该目录存在 `events.out.tfevents.*` 且首个训练点已写入；JSON 日志本身不会产生 TensorBoard 曲线。准备数据和初始化完成前没有训练 loss 曲线是正常的。

本地已验证事件与 JSON 指标一致、TensorBoard 标量面板可用；不等于集群网页已验收。恢复训练沿用 optimizer step 并隐藏恢复点之后的旧曲线；不因此启用自动续训。

## 保存与恢复

| 运行产物 | 内容 |
|---|---|
| `config.json` | 当次实际训练配置 |
| `console.log` / 标准输出 | 来源过滤统计、轨迹任务统计、初始化与验收信息；启动器需保留标准输出 |
| `log.jsonl` | step、分域/模态 loss、任务/来源曝光等 |
| `validation_split.json` | 当次固定留出的 QA / 轨迹身份、验证窗口和划分 SHA256，仅审计 |
| `validation.jsonl` | 每次验证的 step、分域/任务/模态 loss、有效样本数与耗时 |
| `events.out.tfevents.*` | TensorBoard 事件，实际目录见 `tensorboard_ready`；Git 忽略 |
| `checkpoints/checkpoint_*.pt` | 模型、AdamW、双 EMA、step、配置、架构和动作归一化契约 |
| `result.json` | 最终 step、停止原因、运行时长 |

`--resume` 恢复完整状态，`--init-from` 不是主训练 CLI 参数；权重初始化使用 `--set init_from=...`。混训新旧损失归约、动作布局/宽度和归一化契约不兼容时不能直接 resume。数据会重新加载过滤，并按恢复 step 重排；不保证与不间断训练逐样本相同。

当前集群配方 `save_keep=1`、无 milestone 保留：新文件成功原子保存后才删除旧 checkpoint。完整状态保存有显著耗时，预算需单独计入，不能只用秒/step 估算总时长。已提交任务的冻结源码不会跟随本地修改更新。

## 可选兼容分支

`configs/train/` 中的旧图文预训练、SFT、JMaze/VSP 配方以及文本/任务 readout head 仍保留兼容接口，但不是当前混训基线。对应入口为 `scripts.train.train_text_head`、`scripts.train.train_task_head`；前置条件和评测命令统一见 [评测手册](EVALUATION.md)，不把历史模型成绩当作 uflow 三模态结果。
