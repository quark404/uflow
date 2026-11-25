# 训练使用指南

图文＋轨迹混训与纯轨迹训练统一复用 `scripts.train.train → juice.training.engine.train`。
图文单源后训练可设置 `image_text_only_training: true`，复用流式图文加载与按图像隔离的固定验证；完整继承预训练模型，保留原轨迹归一化元数据。
使用 [H20](../deployment/H20/README.md) 或 [5090](../deployment/5090/README.md) 的平台配方与启动器，**禁止按数据集复制训练循环**。环境准备见 [安装](install.md)，数据读取与索引见 [加载](loading.md)。

## 1. 启动前检查（Pre-Flight）

1. **锁定配方与输入：** 在配置文件中明确数据源、动作表示（`joint` / `EEF7` / `EEF8`）、固定归一化统计与已发布的离线任务索引。
2. **校验路径权限：** 确认所有输入均为集群可读的 `/horizon-bucket/` 路径，输出目录与 TensorBoard 目录具备写权限。
3. **冻结源码快照：** 使用私有独立源码快照（`~/uflow-operations/`）启动训练，确保开发仓库的后续修改不会影响运行中的任务。
4. **先预检、再短测：** 先执行 `--dry-run` 校验配置（不加载媒体、不启动 CUDA），再进行包含实际训练、固定验证与保存的短训烟雾测试（Smoke Test）：

```bash
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

- 正式多卡/多机启动使用对应平台提交器（见 `.agent/instructions/cluster.md`）或 `torchrun -m scripts.train.train`。
- 支持通过 `--set KEY=VALUE` 覆盖 YAML 字段，通过 `--max-steps` 限制 optimizer 更新次数。

## 2. Batch 与多域采样

- **Global Batch 公式：** $\text{Global Batch} = \text{GPU 数} \times \text{micro\_batch\_size} \times \text{grad\_accum\_steps}$。
- **步数定义：** 1 个 `step` 对应一次 optimizer 参数更新；数据准备 rank、I/O 线程数与 DataLoader `num_workers` 属于独立并发参数，切勿与 GPU 数混淆（硬件与 batch 默认配置见 `.agent/instructions/training.md`）。

| 配置项 | 控制范围 |
| :--- | :--- |
| `mixed_domain_cycle` | 图文 / 轨迹 microbatch 交替周期与比例（周期长度必须整除 `grad_accum_steps`） |
| `train_datasets`、`vqa_source_weights` | 图文数据源列表及其抽样权重 |
| `task_mixture` | Caption 联合生成 / 文生图 / 图生文任务比例 |
| `vla_tasks` | 轨迹域内各任务及抽样权重 |
| `action_padding_mask_mode` | 默认 `none`，保留原有 `padded` 训练口径；设为 `eef8_slot_mask` 时，要求 `action_mode: padded`、`action_dim: 16`、`action_normalization: hwm_affine`，启用状态时设 `state_dim: 16`。各源按原生 EEF8 维度归一化后，单臂占前 8 维，双臂占满 16 维；缺失臂补零且不参与加噪或损失。推理先切回原生动作宽度再反归一化，单臂可传 8D 状态及可选 `state_mask`。旧 checkpoint 缺省为 `none`，续训不可切换该设置。 |

> **契约隔离：** 上述采样权重仅控制数据进入批次的概率，**不替代**模态 loss 权重（V/L/A 固定为 `1 / 0.25 / 1`）。模型结构见 [架构](architecture.md)，目标函数见 [损失](loss.md)；优化器（AdamW）、EMA、精度、编译及硬件并发参数均以冻结配置为准。

## 3. 固定验证集（Fixed Holdout Validation）

- **启动时静态隔离：** 启动时依据 `validation_seed` 确定性划分留出集，单次训练过程中不重复随机重划：
  - **轨迹数据：** 按完整 `episode` 隔离后再构造验证窗口，留出 episode 的所有训练窗口均被严格排除。
  - **流式图文：** 按图像隔离；配备匹配去重索引时可扩展至跨来源内容隔离（无索引边界见 [加载](loading.md)）。
  - **旧内存 QA 路径：** 按 QA 身份隔离。
  - 实际留出模式、样本身份与数量以生成的 `validation_split.json` 为准，**不可仅凭随机种子推断**。
- **执行与指标：**
  - 正式训练与短测均要求启用 `tensorboard=true` 且 `validation_every > 0`（默认 `validation_every=1000`，短测需设在总步数以内）。
  - 验证阶段不更新模型、优化器或 EMA，结束后自动恢复训练模式与 RNG 状态，结果记录于 `validation.jsonl`。
  - **指标区分：** 验证 loss 不等同于独立 VQA 准确率或机器人任务成功率，正式评测请使用 [evaluation/](../evaluation/README.md)。

## 4. Checkpoint 保存与 TensorBoard 监控

| 配置 / 产物 | 用途与说明 |
| :--- | :--- |
| `ckpt_every`、`save_checkpoints` | 保存间隔步数 / 是否开启保存（训练结束时默认保存一次） |
| `save_keep`、`ckpt_milestones` | 滚动保留的最近 checkpoint 数量 / 永久保留不参与滚动删除的里程碑步数 |
| `config.json`、`log.jsonl` | 冻结后的实际运行参数与逐步训练日志 |
| `validation_split.json`、`validation.jsonl` | 固定验证集样本清单与验证集评估记录 |
| `checkpoints/checkpoint_*.pt` | 完整状态快照（模型权重、AdamW 优化器状态、双 EMA、step 与动作/数据契约） |

- **保存与续训边界：**
  - 仅全局 `rank 0` 负责写入 TensorBoard 事件与 checkpoint。
  - 需长期保留特定节点时，优先使用 `ckpt_milestones` 登记关键步数（或在存储允许时调大 `save_keep`）。
  - `--resume` 恢复完整训练状态（含优化器与步数），`init_from` 仅加载初始化权重；**模型协议或动作/归一化契约不一致时禁止直接续训**。
  - 后训练使用 `posttrain_from=<checkpoint>` 严格加载全部 Raw `model`，重新初始化优化器、双 EMA 和步数；目标数据使用自己的训练集归一化。`use_objective_embedding` 从头训练默认关闭，后训练和续训继承检查点中的嵌入状态和 `num_objectives`；旧检查点可通过配置或权重识别。后训练的 `--dry-run` 不读取权重，自动配置未解析时不报告参数量。
  - 轨迹训练可设 `trajectory_color_jitter: {prob: 0.8, brightness: 0.3, contrast: 0.3, saturation: 0.3, hue: 0.05}`；提供空映射使用这些默认强度，省略、`null` 或 `prob: 0` 则关闭。同一训练样本的当前帧、未来帧及各相机共享本次采样的变换参数和顺序；图文训练、验证及推理不做此增广。
  - Catalog LMDB 轨迹可选 `trajectory_sampling: pack_block_v1`（默认 `global_random`）、`trajectory_active_packs: 4`、`trajectory_pack_window_batches: 64`、`trajectory_pack_scope: rank_shared`。共享模式按 rank 交付的轨迹微批计轮，各 worker 使用同一个加权分位数选组，保留各自的原采样边际；若分片权重不同，则缩小子组以保证逻辑轮内的并集不超过上限。采样器在通过上限预检的确定性分组方案间周期轮换；没有可行分组时启动报错，可调大上限或改用 `worker_independent`（每 worker 计轮）。预取可能同时持有相邻轮次的 pack；关闭句柄不强制回收文件页缓存。续训仍按 step 重建数据流，不回放预取队列。
  - `trajectory_pack_stagger_batches` 默认 `0`；在 `rank_shared` 下可设为小于窗口长度的正数，按 worker 确定性错开切窗，组权重及 worker 分片不变。逻辑切换期的 rank 并集上限为 `2 × trajectory_active_packs`，每 worker 的上限不变；该并集不包含 DataLoader 预取造成的额外在途轮次。
  - 若轨迹 DataLoader 在高并发下出现 `received 0 items of ancdata` 等 FD 交接故障，可设置 `trajectory_worker_sharing_strategy: file_system`（默认 `default`）。仅轨迹训练与留出集 worker 改用 PyTorch 命名共享内存，仍需为 `/dev/shm` 留足空间。
  - Clean2500 集群测速推荐显式配置 `trajectory_sampling: pack_block_v1`、`trajectory_active_packs: 2`、`trajectory_pack_window_batches: 512`、`trajectory_pack_scope: rank_shared`、`trajectory_pack_stagger_batches: 0`、`prefetch: 4`（DataLoader 的 `prefetch_factor`）、`trajectory_persistent_workers: true` 与 `trajectory_worker_sharing_strategy: file_system`。
  - `num_workers` 按每训练 rank、每活跃数据域计。纯轨迹可从 2 卡 / 24 CPU 的 `8` workers/rank、8 卡 / 24 CPU 的 `2` workers/rank 起测，给训练进程、解码和编译留余量；混训还需计入图文 workers。双卡本地 `32` workers/rank 不适用于相同 CPU 预算的集群 Pod。通用配方默认仍为 `8`，持久化仅在有 worker 时生效。
  - 轨迹训练启动将 FD 软上限尝试提至 `trajectory_nofile_soft_limit: 65536`，不得超过继承的硬上限且不降低已有软上限；`0` 保持继承值。HWM 每源每 worker 的 LMDB LRU 保留 `64` 个环境容量，ABC-130K 独立 `ReadonlyStore` 默认 `4`；`pack_block_v1` 继续按 pack 定向回收。
  - 每节点 `LOCAL_RANK=0` 的 `trajectory_nofile` 启动日志记录生效的 FD 软/硬上限、CPU affinity 核数、可读取的 cgroup v2 CPU 配额和 `/dev/shm` 可用字节；不要用 affinity 核数替代容器 CPU 配额。
  - 若 `--max-steps` 覆盖范围内没有验证步，仍构建并记录固定 holdout，但不启动验证 worker 或其预取；`save_checkpoints: false` 可单独关闭测速落盘。
  - 无图文的纯轨迹训练可显式设 `validation_every: 0` 与 `validation_trajectory_episodes: 0`。所有源必须声明 `validation_episodes: []`，统计也不得绑定任何留出；仍保存 checkpoint，但不能在此模式下续跑带验证分割的 checkpoint。
- **TensorBoard 排查与耗时估算：**
  - 事件目录优先级：显式 `tensorboard_dir` → 环境变量 `TENSORBOARD_DIR` → 运行输出目录；集群提交器自动挂载至 `/job_tboard/<run_name>`，禁止在配置中硬编码平台内部物理路径。
  - **空面板排查：** 依次核对日志中的 `tensorboard_ready` 真实路径、事件文件是否生成、首条 scalar 是否写入，最后检查平台看板的挂载映射。
  - **标量口径：** stdout、JSONL 和 TensorBoard 共用同一份精简记录。单域训练省略域损失分项；未激活的目标不补零。验证域标量位于 `validation/vqa/`、`validation/trajectory/`；固定样本身份与计数仍以 `validation_split.json` 为准。
  - `data_wait_s`（TensorBoard `train/data_wait_s`）是当步所有梯度累积微批在 `next(loader)` 内的墙钟耗时之和，分布式日志取各 rank 的最大值，不包含主进程批处理准备、编码或 H2D。
  - **EEF8 诊断：** `eef8_diagnostics` 默认关闭；启用后常规日志仅输出 XYZ、四元数和夹爪的 `flow_mse` 与 `prediction_mae`。需要逐臂夹爪细项时，再显式设置 `eef8_diagnostics_detailed: true`。
  - **耗时估算：** `last_step_seconds` 是最近一步在各 rank 上的最大训练用时；`sec_per_step` 是扣除验证用时的运行均值，包含此前步的 checkpoint 保存等循环开销。
