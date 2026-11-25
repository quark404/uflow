# 训练使用指南

图文＋轨迹混训与纯轨迹训练统一走 `scripts.train.train → juice.training.engine.train`（图文单源后训练设 `image_text_only_training: true`）。平台启动器见 [H20](../deployment/H20/README.md) 与 [5090](../deployment/5090/README.md)，数据加载与索引见 [loading.md](loading.md)。

## 1. 启动前检查

1. 锁定配方中的数据源、动作表示（`joint` / `EEF7` / `EEF8`）、归一化统计与已发布的离线任务索引，确保路径均为集群可读的 `/horizon-bucket/`。
2. 正式长训使用独立源码快照（`~/uflow-operations/`），先 `--dry-run` 再短测：

```bash
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

支持 `--set KEY=VALUE` 覆盖字段及 `--max-steps` 限制更新步数；多卡/多机用平台提交器或 `torchrun -m scripts.train.train`。

## 2. Batch、多域采样与动作契约

- **Global Batch**：`GPU 数 × micro_batch_size × grad_accum_steps`（1 step = 1 次 optimizer 更新）。
- **模态 Loss 权重**：V / L / A 固定为 `1 / 0.25 / 1`，与下列采样权重独立。

| 配置项 | 说明 |
| :--- | :--- |
| `mixed_domain_cycle` | 图文 / 轨迹 microbatch 交替周期（长度须整除 `grad_accum_steps`） |
| `train_datasets` / `vqa_source_weights` | 图文数据源及抽样权重 |
| `task_mixture` / `vla_tasks` | Caption 方向比例 / 轨迹域各任务及权重 |
| `action_padding_mask_mode` | 默认 `none`；设为 `eef8_slot_mask` 时要求 `action_mode: padded`、`action_dim: 16`、`hwm_affine`（启用 state 时 `state_dim: 16`）。单臂占前 8 维，缺失臂补零不参与加噪与 loss；续训不可切换。 |

## 3. 轨迹 DataLoader（2–32 卡统一标准）

所有 2–32 卡轨迹训练统一采用 **`8w / p8 / t8`** 与纯全局随机采样（`global_random`），不随卡数调整：

```yaml
num_workers: 8
prefetch: 8
trajectory_io_threads: 8
trajectory_persistent_workers: true
trajectory_worker_sharing_strategy: file_system
```

- **保序并发**：worker 主线程按原 RNG 抽样，`trajectory_io_threads` 线程池并发读取、解码与拼图，严格按原顺序交付（在途上限 `2 × t`）。排障可设 `trajectory_io_threads: 0` 或 `trajectory_worker_sharing_strategy: default`。
- **长 `TMPDIR` 自动兜底**：启用 `file_system` 时，若 `TMPDIR`（或 `TEMP`/`TMP`）超过 48 字节或不可写，入口自动切至 `/tmp/u_<uid>`（`0700`）并记录 `trajectory_shm_tmpdir_fallback`，防止 PyTorch `torch_shm_manager` Unix socket 超 108 字节上限。
- **FD 与遥测**：启动自动将 FD 软上限提至 `trajectory_nofile_soft_limit: 65536`（不超硬上限）；每节点 `LOCAL_RANK=0` 打印 `trajectory_nofile`（生效 FD、CPU affinity、cgroup v2 配额、`/dev/shm` 可用空间）。HWM 单 reader LMDB LRU 上限 `64`。

## 4. 固定验证、Checkpoint 与监控

- **固定留出验证**：启动时按 `validation_seed` 静态隔离（轨迹按整 episode、流式图文按图像），实际清单以 `validation_split.json` 为准，结果写入 `validation.jsonl`（验证 loss 不等于仿真/VQA 评测分数）。纯轨迹无留出模式可显式设 `validation_every: 0` 且 `validation_trajectory_episodes: 0`（要求所有源 `validation_episodes: []`）。
- **保存与续训**：仅全局 `rank 0` 写 TensorBoard 与 checkpoint（`ckpt_every`、`save_keep`、`ckpt_milestones`）。
  - `--resume`：恢复完整状态，要求协议与归一化契约一致；
  - `posttrain_from=<ckpt>`：严格加载 Raw `model` 权重，重置优化器/双 EMA/步数，使用目标数据自身归一化；
  - `use_objective_embedding`：从头训练默认关闭，续训/后训练继承 checkpoint 状态；
  - `trajectory_color_jitter`：默认关闭；启用时同一样本的当前/未来帧与各视角共享变换参数。
- **关键监控标量**：
  - `train/data_wait_s`：当步所有累积微批在 `next(loader)` 内的墙钟耗时之和（取各 rank 最大值）；
  - `last_step_seconds` / `sec_per_step`：最近单步最大用时 / 扣除验证的运行均值；
  - `eef8_diagnostics`：默认关闭；开启后输出 XYZ、四元数、夹爪的 `flow_mse` / `prediction_mae`（`eef8_diagnostics_detailed: true` 输出逐臂细项）。