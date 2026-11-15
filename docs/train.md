# uflow 训练手册

所有配方复用 `scripts.train.train → juice.training.engine.train`。
平台负责环境、资源和源码快照；数据集不各自实现训练循环。

## 选择入口

| 路线 | 入口 |
|---|---|
| 图文＋ABC 混训 | `scripts.train.train`，H20 配置在 `deployment/H20/configs/local_1b_bucket.yaml` |
| RoboTwin 纯轨迹 | `deployment.H20.train_robotwin2`；pretrain / posttrain × joint / EEF7 / EEF8，支持同表示 state |
| H20 本地 Docker | `deployment/H20/run_local_1b_2gpu.sh`、`run_robotwin2_local.sh` |
| H20 多机提交 | `deployment.H20.submit_1b_multinode`，详见 [H20 手册](../deployment/H20/README.md) |
| 5090 | [独立平台手册](../deployment/5090/README.md)，仍复用同一训练核心 |

数据范围以实际运行配置和 [训练数据台账](../data/vqa/README.md) 为准，
登记了来源不代表训练自动使用它。`configs/` 是共享或可选配方，不是当前 H20 基线。
RoboTwin 参数、归一化与 state 规则见 [RoboTwin](../data/trajectory/robotwin.md)。

## 启动规则

- 输入只读 bucket；本地输出 JFS，集群输出 `/job_data/uflow`；不用 home 存训练产物。
- `batch_size = micro_batch_size × grad_accum_steps × 训练GPU数`；一个 step 是一次 optimizer 更新。
- 准备 rank、准备 I/O 线程和 DataLoader workers 是不同参数，不能按 GPU 数混为一谈。
- 配置预检不读数据、不启动 CUDA；真实短训、全量数据和跨节点 NCCL 需各自验收。
- 长训使用独立源码和配置快照；改开发仓库不会更新已经冻结的运行代码。
- 正式训练入口要求 `tensorboard=true`、`validation_every>0`；禁用时启动前报错，
  不静默删除监控或验证。当前配方默认每1,000步验证；短测需将频率设在测试步数以内。

```bash
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

真正执行使用 `torchrun -m scripts.train.train` 或平台启动器。
`--set KEY=VALUE` 按 YAML 解析；`--max-steps` 限制短测更新次数。
迁移目录后用新路径，不保留旧目录转发，也不改写历史运行配置。

## 数据和损失

启动时核对来源、英文文本、动作 / state、归一化和时间对齐；媒体按采样按需读取。
已有 catalog / 可选任务索引是来源和任务描述，不是媒体副本；不会重新打包 bucket 数据。
来源 adapter、任务构造、采样与 loss 的职责分离，见 [项目布局](layout.md)。

训练使用配置指定的 BF16、AdamW、EMA、DDP 和编译设置，不因目录整理改变算法。
整步 loss 按有效目标统计归约，microbatch 不持有整步计算图；
公式见 [混训损失](loss.md)，基线和耗时见
[训练性能](performance.md)、[H20 优化结论](../deployment/H20/optimization/README.md)。

## 任务配比

按层独立控制，不修改loss系数，也不复制或合并数据集：

| 配置 | 控制范围 |
|---|---|
| `mixed_domain_cycle` | 图文/轨迹microbatch比例；周期长度须整除accum，如`[vqa, trajectory]`为1:1 |
| `vqa_source_weights` | 图文来源抽样比例，与`train_datasets`一一对应 |
| `task_mixture` | Caption的joint/T2I/I2T三个任务比例 |
| `vla_tasks` | 轨迹任务抽样权重；按每任务候选数量校正，不因长任务窗口更多改变目标比例 |

RoboTwin H20/5090入口用`--tasks`选任务、`--task-weights`改权重，生成规则与训练配置同步；
权重0移除该任务。VL→A=`action_policy`，VA→V=`world_model_no_language`，
VLA→V=`world_model`，VL→VA=`joint_va`。例如：

```bash
python -m deployment.H20.train_robotwin2 \
  --stage posttrain --action joint --state none --sources robotwin2_0 \
  --gpus 2 --run-name policy3-world1 --output-root /path/to/jfs-output \
  --tasks action_policy world_model_no_language \
  --task-weights action_policy=3 world_model_no_language=1
```

这是轨迹域内约3:1抽样，不保证每个batch恰好3:1；固定验证仍覆盖每个启用任务。
通用混训用`--set 'vla_tasks={...}'`，需保留图文目标并与任务YAML的启用规则一致。
改变micro时同步计算global batch；两卡micro32/accum2与micro64/accum1均为128，
纯轨迹可这样保持有效batch，混训还需满足域周期约束。

## 固定验证集

每次启动按 `validation_seed` 留出，单次训练内固定不重抽：
轨迹按完整 episode 隔离，所有帧和任务从训练中排除；每种可用任务固定取一个验证窗口。
混训默认数量为 100 条轨迹、1,000 条图文样本；纯轨迹不创建 VQA 验证集。
流式 LMDB 按配置目录内的物理图像隔离；旧内存 VQA 路径仅按 QA 身份隔离，
实际方式和数量以 `validation_split.json` 为准。

`validation_every` 控制频率。验证用 `eval()` / `no_grad()`，不更新模型、AdamW 或 EMA，
并恢复训练模式和 RNG。`validation.jsonl` 保存 loss、计数和耗时；
`sec_per_step` 不含验证和 checkpoint 保存，预算要另外计入这两项。
验证 loss 与 `evaluation/` 的 VQA 准确率、仿真成功率不同。

## 日志与保存

只有全局 rank 0 写日志和 checkpoint。集群 TensorBoard 写 `/job_tboard/<run_name>/`，
平台网页负责映射；不要写死网页显示的 `/cpfs/.../<job_id>`。
显式 `tensorboard_dir` 优先，其次 `TENSORBOARD_DIR`，最后运行目录；
启用前运行环境必须包含 TensorBoard，不在训练节点临时在线安装。
`No dashboards are active` 时检查 `tensorboard_ready`、事件文件及首条训练记录。

| 产物 | 内容 |
|---|---|
| `config.json`、`log.jsonl` | 实际配置、训练 loss、吞吐和显存 |
| `validation_split.json`、`validation.jsonl` | 固定留出身份、验证曲线和耗时 |
| `tensorboard/` 或显式日志目录 | `train/*`、`validation/*`、优化与性能曲线 |
| `checkpoints/checkpoint_*.pt` | 模型、AdamW、双 EMA、step、架构与动作 / state 契约 |

保存频率和保留策略由 `ckpt_every`、`save_keep`、`ckpt_milestones` 明确指定，不假定只保留最后。
`--resume` 恢复完整状态，权重初始化用 `--set init_from=...`；两者不能混淆。
损失归约、动作布局或归一化不兼容时禁止直接恢复；本次整理不启动自动续训。
