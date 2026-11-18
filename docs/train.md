# 训练使用

图文＋轨迹混训和纯轨迹训练都复用 `scripts.train.train → juice.training.engine.train`。
使用 [H20](../deployment/H20/README.md) 或 [5090](../deployment/5090/README.md) 的配方和启动器，不复制训练循环。

## 启动前

1. 在运行配置选择数据源、动作表示、固定归一化和已发布任务索引。
2. 确认输入均为集群可读的 bucket 路径，输出和 TensorBoard 目录可写。
3. 用独立源码快照启动，开发仓库后续修改不更新运行中的训练。
4. 先预检配置，再做有实际训练、验证和保存的短测；预检不加载媒体或启动 CUDA。

```bash
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

实际训练用平台启动器或 `torchrun -m scripts.train.train`。
`--set KEY=VALUE` 覆盖 YAML 字段，`--max-steps` 限制 optimizer 更新次数。
环境准备见 [安装](install.md)，数据读取见 [加载](loading.md)。

## Batch 和采样

`global batch = GPU 数 × micro_batch_size × grad_accum_steps`。
一个 step 是一次 optimizer 更新；准备 rank、I/O 线程、DataLoader worker 不是同一个参数。

| 配置 | 控制 |
|---|---|
| `mixed_domain_cycle` | 图文/轨迹 microbatch 比例；周期长度须整除 accum |
| `train_datasets`、`vqa_source_weights` | 图文来源及其抽样比例 |
| `task_mixture` | Caption 联合生成 / 文生图 / 图生文比例 |
| `vla_tasks` | 轨迹域内任务及抽样权重 |

这些采样参数不替代模态 loss 系数。模型角色见 [架构](architecture.md)，目标和指标见 [损失](loss.md)。
优化器、EMA、精度、编译及硬件并发直接以冻结配置为准。

## 固定验证集

启动按 `validation_seed` 选择留出，单次训练中不重复随机划分。
轨迹按完整 episode 隔离，再为可用任务选验证窗口；这些 episode 的所有训练窗口都排除。
流式图文按图像隔离；匹配去重索引可扩展到跨来源内容隔离，无索引的边界见 [加载](loading.md)。
旧内存 QA 路径按 QA 身份隔离。实际模式、身份和数量查看 `validation_split.json`，不能只凭种子推断。

正式入口要求 `tensorboard=true`、`validation_every>0`。
`validation_every=1000` 表示每 1,000 次更新验证；短测应设到总步数以内。
验证不更新模型、优化器或 EMA，会恢复训练模式与 RNG，记录于 `validation.jsonl`。
验证 loss 与独立 VQA 准确率、机器人成功率不同，benchmark 入口在 [evaluation/](../evaluation/README.md)。

## 保存与 TensorBoard

| 配置 / 产物 | 用途 |
|---|---|
| `ckpt_every`、`save_checkpoints` | 保存频率 / 是否保存；结束时也保存 |
| `save_keep`、`ckpt_milestones` | 滚动保留数量 / 不参与滚动删除的步数 |
| `config.json`、`log.jsonl` | 实际参数与训练记录 |
| `validation_split.json`、`validation.jsonl` | 留出身份与验证记录 |
| `checkpoints/checkpoint_*.pt` | 模型、优化器、双 EMA、step 和数据契约 |

需要一直保留 checkpoint 时，将 `save_keep` 设为覆盖本次全部保存次数，或明确登记所有保存里程碑。
`--resume` 恢复完整训练状态，`init_from` 只初始化权重；协议或动作契约不同不能直接续训。

只有全局 rank 0 写事件和 checkpoint。TensorBoard 目录依次取显式 `tensorboard_dir`、
`TENSORBOARD_DIR`、运行目录；集群启动器使用平台 `/job_tboard` 挂载，不硬编码网页物理路径。
空面板先检查 `tensorboard_ready` 的真实目录、事件文件和首条 scalar，再检查平台读取路径。
`sec_per_step` 不包含验证和 checkpoint 保存，预计总时长需另加两项。
