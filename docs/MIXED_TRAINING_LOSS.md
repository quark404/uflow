# VQA＋轨迹混训损失

**当前目标：一套 MM-RiT、AdamW 和 EMA，按任务启用 V/L/A 生成损失；整次 optimizer step 按域、模态、有效目标归约。** 本文只维护目标定义与正确性，性能见 [训练报告](../TRAINING_PERFORMANCE.md)，采样配方见 [数据版本](../data/TRAINING_DATASETS.md)。

## 三层控制，不要混用

| 层 | 当前选择 | 控制什么 |
|---|---|---|
| 数据域 | VQA / 轨迹交替 microbatch | 整步样本中两域各约50% |
| 域内采样 | 四VQA源等权，七轨迹任务等权 | 来源/任务曝光，不等于梯度强度 |
| 模态系数 | V/L/A = 1 / 0.25 / 1 | 各域内对应生成目标的 loss 权重 |

不根据一个样本生成几种模态再除以模态数量；不把采样比例在 loss 中重复乘两次。单目标或多目标缺少的监督项为零，不补造标签。

## 哪些目标贡献损失

| 生成目标 | 启用项 |
|---|---|
| A | `L_A` |
| V | `L_V` |
| L（含VQA答案） | `0.25 L_L` |
| V＋A | `L_V + L_A` |
| L＋A | `0.25 L_L + L_A` |
| V＋L | `L_V + 0.25 L_L` |
| V＋L＋A | `L_V + 0.25 L_L + L_A` |

该表只说明激活哪些项；分母来自整步内同域所有该模态有效目标，不是每个任务分别平均后直接相加。`world_model` 和可选的 `world_model_no_language` 的已知动作是条件，只监督未来视觉；后者屏蔽语言条件，不添加文本或动作生成损失，规则与验收见[轨迹任务](../data/trajectory_tasks/README.md#无语言动作条件视觉预测)。

## 独立噪声时间与 mask

三个模态各自采样噪声和时间，每个样本的同一目标流共享一个时间：

```text
base = sigmoid(N(mu, sigma))
tau = base / (shift - (shift - 1) * base)
z_tau = tau * clean + (1 - tau) * noise
error = ((predicted_clean - clean) / max(1 - tau, 0.05)) ** 2
```

| 模态 | mu / sigma / shift | 噪声标准差 |
|---|---|---:|
| V | 0 / 1 / 8.485 | 1 |
| L | -1.5 / 0.8 / 1 | 2 |
| A | 0 / 1 / 1 | 1 |

这是当前混训 YAML 的值，不是所有历史配置默认值。条件流保持干净；输入问题/指令和目标答案/子任务分别编码，避免目标泄漏。当前没有移植逐 token 时间或 span corruption。

先对通道求均值，再统计有效目标位置。语言监督内容和 EOS，不监督 PAD；视觉只监督目标图像；padded32 动作仅计有效时间步，但包含全部32维，补零维的干净目标仍为零。字段 mask 的异构动作分支有不同计数单位，不属于当前混训公式的直接适用范围。

## 为什么改为整步归约

旧方式先分别计算 microbatch 的平均 loss，再对 micro 求平均。答案长度、激活模态不同，就会使更改 micro 同时改变训练目标。例如两条答案有1/3个有效 token，token误差为1/9：分开求均值后平均为5，合并目标后平均为7；这不是浮点误差。

当前 `domain_window_v1` 对固定 global batch 使用：

```text
L[domain, modality] = 有效目标误差总和 / 有效目标总数
L_step = p_vqa * (0.25 * L[vqa,L])
       + p_trajectory * (L[trajectory,V] + 0.25 * L[trajectory,L] + L[trajectory,A])
```

统计覆盖本步所有 rank、所有累积 micro。`p` 来自本步实际域样本占比，标准交替周期为0.5/0.5；没有目标的项记零。VQA与轨迹的语言分母分开，避免长文本暗中改变两域权重。

训练器先在 CPU 准备本步数据与有效 mask，跨 rank 汇总分母，再逐 micro 编码、前向与反向；不持有整个 step 的 GPU 计算图，不保存筛选样本索引。实现为 `mixed_data.py` 的 `prepare_mixed_window`、`mixed_window_normalizations` 和 `trainer.py`。

**这是相对旧实现的目标定义变更，不承诺与旧 micro1 训练等价。** 保证的范围是：固定样本、目标、噪声和时间后，新方式的 micro1/2/4 切分给出一致目标和梯度；改变采样或 global batch 仍可能改变结果。

## 参考依据与当前边界

原始 JUICE 的已核对依据为论文 `2610.28801` §3.4、附录 A.6.1 式(11)–(15)，官方代码提交 `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`；历史核对证据位于 JFS 的 `outputs/data-check/juice-loss-review/`（仓库 `outputs` 指向 JFS）。

沿用的是连续表征 Flow、按目标 mask 监督、分模态有效位置均值与固定文本系数。**原始论文是图文模型，不能据此称动作流或整步分域归约也来自原论文。** 原实现使用 microbatch 目标；uflow 为将 micro 用作性能参数，明确选择了整步分域目标。两种是不同目标定义，尚未以长期质量对照证明新的更优。

当前问题与答案分开编码，语言目标画布为128；`qa_answer_window=32` 仍用于候选过滤，不是已实现32-token独立生成组。混训不复制旧图文路径的 PAD tail loss，不使用 VQA 分类交叉熵或额外跨模态一致性损失。推理 `sample_vla` 仍为均匀 Euler 网格，评测前需单独核对各流推理设置。

## 验证与后续

- CPU 单/多rank对照覆盖 mask、单/双/三目标、跨micro梯度和连续 AdamW 更新；入口为 `tests/test_mixed_loss.py`、`tests/test_mixed_training.py`。
- 完整模型四卡 micro4 的100步已通过，见性能报告；这不等于全量/32卡质量或收敛验收。
- Checkpoint 记录归约版本；旧混训 checkpoint 不能静默按新目标 resume。非混训兼容路径保留其原归约。
- 日志分别看总 loss、域/模态 loss、有效目标数、任务/来源曝光。日志统计是被记录 step 的结果，不是自上次打印起的累计。
- 后续先固定评测，再比较域/模态权重、有效token与样本加权等选择；不将性能调优和损失消融混成一组实验。
