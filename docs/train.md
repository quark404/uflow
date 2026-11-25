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

### 轨迹 DataLoader

2–32 卡轨迹训练统一采用 `8w/p8/t8`，不随卡数调整：

```yaml
num_workers: 8
prefetch: 8
trajectory_io_threads: 8
trajectory_persistent_workers: true
trajectory_worker_sharing_strategy: file_system
```

- `num_workers` 按每训练 rank、每活跃数据域计；`prefetch` 是每个 worker 的 `prefetch_factor`。混训需另计图文 worker；只有轨迹 worker 使用这里的 `trajectory_*` 设置。旧配方的显式值仍优先于默认值。
- 采样只走全局加权随机（`global_random`），按 rank / worker 分区，不按 LMDB pack 限制候选窗口。worker 主线程生成样本索引，I/O 线程并发读取、解码和拼图，按原顺序交付；在途样本数不超过线程数的两倍。续训按 step 重建数据流，不回放预取队列。复用历史配置时须删掉局部采样相关字段。
- `file_system` 仅在轨迹训练和留出集 worker 内启用 PyTorch 命名共享内存；持久化只在有 worker 时生效。启动前核对容器的 CPU、`/dev/shm` 和 FD 预算，I/O 线程各自持有 reader 缓存。排障时可显式设置 `trajectory_io_threads: 0` 或 `trajectory_worker_sharing_strategy: default`。
- 启用 `file_system` 时，训练入口会在创建进程组和 DataLoader 前检查 `TMPDIR`（未设时依次检查 `TEMP`、`TMP`）。路径超过 48 字节或不可写时，使用权限为 `0700` 的 `/tmp/u_<uid>` 并记录 `trajectory_shm_tmpdir_fallback`，避免 PyTorch 共享内存管理器的 Unix socket 路径超限。
- 训练启动尝试将 FD 软上限提至 `trajectory_nofile_soft_limit: 65536`，不超过继承的硬上限，也不降低已有软上限；`0` 保持继承值。HWM 每个 reader 的 LMDB LRU 容量为 `64` 个环境，ABC-130K 独立 `ReadonlyStore` 默认为 `4`。
- 每节点 `LOCAL_RANK=0` 的 `trajectory_nofile` 日志记录生效的 FD 软/硬上限、CPU affinity 核数、可读取的 cgroup v2 CPU 配额和 `/dev/shm` 可用字节；不要用 affinity 核数替代容器 CPU 配额。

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
  - 若 `--max-steps` 覆盖范围内没有验证步，仍构建并记录固定 holdout，但不启动验证 worker 或其预取；`save_checkpoints: false` 可单独关闭测速落盘。
  - 无图文的纯轨迹训练可显式设 `validation_every: 0` 与 `validation_trajectory_episodes: 0`。所有源必须声明 `validation_episodes: []`，统计也不得绑定任何留出；仍保存 checkpoint，但不能在此模式下续跑带验证分割的 checkpoint。
- **TensorBoard 排查与耗时估算：**
  - 事件目录优先级：显式 `tensorboard_dir` → 环境变量 `TENSORBOARD_DIR` → 运行输出目录；集群提交器自动挂载至 `/job_tboard/<run_name>`，禁止在配置中硬编码平台内部物理路径。
  - **空面板排查：** 依次核对日志中的 `tensorboard_ready` 真实路径、事件文件是否生成、首条 scalar 是否写入，最后检查平台看板的挂载映射。
  - **标量口径：** stdout、JSONL 和 TensorBoard 共用同一份精简记录。单域训练省略域损失分项；未激活的目标不补零。验证域标量位于 `validation/vqa/`、`validation/trajectory/`；固定样本身份与计数仍以 `validation_split.json` 为准。
  - `data_wait_s`（TensorBoard `train/data_wait_s`）是当步所有梯度累积微批在 `next(loader)` 内的墙钟耗时之和，分布式日志取各 rank 的最大值，不包含主进程批处理准备、编码或 H2D。
  - **EEF8 诊断：** `eef8_diagnostics` 默认关闭；启用后常规日志仅输出 XYZ、四元数和夹爪的 `flow_mse` 与 `prediction_mae`。需要逐臂夹爪细项时，再显式设置 `eef8_diagnostics_detailed: true`。
  - **耗时估算：** `last_step_seconds` 是最近一步在各 rank 上的最大训练用时；`sec_per_step` 是扣除验证用时的运行均值，包含此前步的 checkpoint 保存等循环开销。
