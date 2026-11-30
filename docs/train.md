# 训练引擎与超参契约

图文＋轨迹混训与纯轨迹训练统一走 `scripts.train.train → juice.training.engine.train`（纯图文后训设 `image_text_only_training: true`）。数据并发见 [loading.md](loading.md)，提卡命令见 [scripts/launch/README.md](../scripts/launch/README.md)。

## 1. Batch、采样与动作契约

- **Global Batch**：`GPU 数 × micro_batch_size × grad_accum_steps`（1 step = 1 次 optimizer 更新）。
- **模态 Loss 权重**：V / L / A 固定为 `1 / 0.25 / 1`，与采样权重独立。

| 配置项 | 说明 |
| :--- | :--- |
| `mixed_domain_cycle` | 图文 / 轨迹 microbatch 交替周期（长度须整除 `grad_accum_steps`） |
| `train_datasets` / `vqa_source_weights` | 图文数据源与抽样权重 |
| `task_mixture` / `vla_tasks` | Caption 方向比例 / 轨迹域各任务及权重 |
| `action_padding_mask_mode` | 设为 `eef8_slot_mask` 时要求 `action_dim: 16`、`hwm_affine`；单臂占前 8 维，缺失臂补零不参与加噪与 loss，续训不可切换 |

## 2. 续训、后训与监控

- **Checkpoint 落盘**：仅全局 `rank 0` 写 TensorBoard、checkpoint 与 `validation.jsonl`（flow loss 不等于仿真/VQA 评测分）。
  - `--resume`：恢复完整训练状态，要求协议与归一化契约一致；
  - `posttrain_from=<ckpt>`：加载 Raw `model` 权重，重置优化器、EMA 与步数，使用目标数据自身归一化；
  - `use_objective_embedding` 与 `trajectory_color_jitter` 默认均关闭。
- **关键监控标量**：`train/data_wait_s`（当步数据等待总耗时）、`last_step_seconds` / `sec_per_step`、`eef8_diagnostics`（按需开启 XYZ/四元数/夹爪分项误差）。