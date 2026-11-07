# 5090 混合训练 TensorBoard 指标

V0 流式图文开启验证时，使用 `validation/image_text/loss`、`validation/image_text/loss_V`、`validation/image_text/loss_L` 和各实际出现的 `validation/image_text/loss_task_*`；它们包括 VQA 与 caption，不等同于下方旧版的 `validation/vqa/loss`。轨迹标签保持不变。

本文按当前代码和 `training_submit/5090/configs/mixed_1b_4gpu_20k.yaml` 整理，说明精简后保留的曲线。

## 查看前先了解

- 当前配置为 4 卡、micro batch 2、梯度累积 8、global batch 64；混合 VQA 和轨迹，训练日志首步、每 100 step 和最后一步写一次。记录的是**该 optimizer step** 的数据，不是前 100 步的平均值。
- 验证在 5000、10000、15000、20000 step 进行。固定留出 1000 条 VQA、100 个轨迹 episode；此前实际运行每个 episode 对应 4 类任务窗口，共 400 条轨迹验证样本。曲线上的连线不代表中间 step 实测。
- 另有 `run/config` 文本。标签数量由任务配置及实际记录决定；未到验证时不会出现验证标签，V0增加caption后不能沿用旧版固定标签总数。
- 标量写在 `/job_tboard/<run_name>/`；此前集群任务文件浏览页面的 `output/` 旁可找到 `tboardlog/<run_name>/`。平台 TensorBoard 标签页的浏览器显示尚未亲自验证。
- 标签精简只影响新运行，历史 TensorBoard 事件保留原标签，不会自动更新。
- 已修复同一秒内重建writer的事件文件排序问题：新writer启动时等待至已有事件文件时间戳的下一秒，通常不超过1秒，不增加训练单步开销、不重写历史日志。恢复保留checkpoint步并隐藏之后的废弃步骤；事件时间戳明显超前则报系统时钟错误，避免无限等待。CPU回归覆盖计数9→10边界，完整集群恢复仍需验收。
- loss 是 flow-matching 的误差或其加权结果，通常越低越好，但不等同于 VQA 答案准确率、机器人执行成功率或官方测试集成绩。训练和验证的归一化口径不同，绝对值不要直接当作一一对应。

## 验证指标

这些用于查看固定留出样本上的表现。`V`、`L`、`A` 分别表示视觉、语言、动作，模态曲线名没有 VQA 或 trajectory 前缀。

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `validation/loss` | VQA 和轨迹域 loss 按当前域比例各 50% 合成。 | 看整体验证趋势。 |
| `validation/vqa/loss` | VQA 验证域 loss；当前只有语言目标，使用语言权重 0.25。 | 看 VQA 验证趋势。 |
| `validation/trajectory/loss` | 轨迹验证域 V、L、A 目标误差按权重 1、0.25、1 合成；当前轨迹任务无语言目标。 | 看轨迹整体验证趋势。 |
| `validation/loss_V` | 轨迹的视觉目标误差，未乘视觉权重。 | 看视觉预测。 |
| `validation/loss_L` | VQA 的语言目标误差，未乘语言权重。 | 看答案语言预测。 |
| `validation/loss_A` | 轨迹的动作目标误差，未乘动作权重；padded 模式下包含有效动作 token 的真实维度和填充维度。 | 看总体动作预测。 |
| `validation/trajectory/loss_A_native` | 只统计轨迹有效动作的真实维度误差，未乘动作权重。 | 区分真实动作与 padding 的影响。 |
| `validation/trajectory/loss_task_action_policy` | `action_policy` 任务的加权目标 loss；目标为动作 A。 | 单独看动作策略。 |
| `validation/trajectory/loss_task_goal_prediction` | `goal_prediction` 任务的加权目标 loss；目标为视觉 V。 | 看目标视觉预测。 |
| `validation/trajectory/loss_task_world_model` | `world_model` 任务的加权目标 loss；以动作等为条件，预测视觉 V。 | 看世界模型视觉预测。 |
| `validation/trajectory/loss_task_joint_va` | `joint_va` 任务视觉 V 与动作 A 的加权目标 loss 之和。 | 看联合预测。 |
| `validation/trajectory/loss_task_world_model_no_language` | `VA→V`任务的视觉目标 loss；当前视觉和动作作条件，不输入语言。 | 与带语言的世界模型任务分别观察。 |
| `validation/seconds` | 本次完整验证耗时，单位秒。 | 看验证开销。 |

验证的 `loss_V` 从轨迹 `loss_target_V` 取值，`loss_L` 从 VQA `loss_target_L` 取值，`loss_A` 从轨迹 `loss_target_A` 取值；它们不把另一域没有对应目标的零值混进来。完整验证明细仍保存在运行目录 `validation.jsonl`，包括任务×模态、目标数量、采样时间和动作 padding 等诊断。

## 训练 loss

训练 loss 用于看优化过程；每点只反映当前记录步的所有累积 microbatch 和分布式汇总，并非全训练集评价。当前模态权重为 V=1、L=0.25、A=1。

### 汇总及模态：8 个

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `train/loss` | 当前步按域比例、目标归一化和模态权重得到的训练总 loss。 | 看优化总体趋势。 |
| `train/loss_vqa` | 当前步 VQA 域条件 loss；已使用模态权重。 | 看 VQA 训练趋势。 |
| `train/loss_trajectory` | 当前步轨迹域条件 loss；已使用模态权重。 | 看轨迹训练趋势。 |
| `train/loss_V` | 视觉目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看视觉对训练 loss 的贡献。 |
| `train/loss_L` | 语言目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看语言对训练 loss 的贡献。 |
| `train/loss_A` | 动作目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看动作对训练 loss 的贡献。 |
| `train/loss_A_native` | 当前步有效动作真实维度的平均误差，未加权。 | 看真实动作维度的训练误差。 |
| `train/loss_A_padding` | 当前步有效动作填充维度的平均误差，未加权。 | 检查 padding 是否影响总体动作 loss。 |

### 目标误差：3 个

这三项是当前步对应模态的**有效目标平均误差**，不乘模态权重；与上面的 `train/loss_V`、`train/loss_L`、`train/loss_A` 归一化口径不同，不应混作同一指标。

| 标签 | 含义 |
|---|---|
| `train/loss_target_V` | 当前步视觉目标的平均误差。 |
| `train/loss_target_L` | 当前步语言目标的平均误差。 |
| `train/loss_target_A` | 当前步动作目标的平均误差；包含 padded 动作维度。 |

### 按任务汇总：5 个

各任务 loss 为该任务的 V、L、A 平均目标误差按模态权重加总；某任务当步未出现时可能为 0，不能理解为任务已经学会。

| 标签 | 含义 |
|---|---|
| `train/loss_task_action_policy` | 动作策略任务，目标 A。 |
| `train/loss_task_goal_prediction` | 目标视觉预测任务，目标 V。 |
| `train/loss_task_world_model` | 世界模型任务，目标 V。 |
| `train/loss_task_joint_va` | 视觉和动作联合预测任务，目标 V、A。 |
| `train/loss_task_world_model_no_language` | 不输入语言的VA→V任务，目标V。 |
| `train/loss_task_world_model_no_language` | 无语言世界模型任务，当前视觉和动作预测未来视觉，目标 V。 |

### 联合任务模态细分：2 个

联合任务的两个分量都是未加权的有效目标误差；当前步没有该任务时为 0，不代表模型已学会。

| 标签 | 含义 |
|---|---|
| `train/loss_task_joint_va_V` | 联合任务的视觉目标误差。 |
| `train/loss_task_joint_va_A` | 联合任务的动作目标误差。 |

重复加权项和单模态任务细分不再写入 TensorBoard；完整训练记录仍写入 `log.jsonl`，不影响损失计算。

## 数据与采样诊断：7 个

计数均指**当前记录的一个 optimizer step**，不是数据集总大小或整个训练过程的累计量。`active_*` 已按梯度累积和 world size 汇总。

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `train/domain_vqa` | 当前步 microbatch 中 VQA 域的比例；当前正常为 0.5。 | 检查域混合。 |
| `train/active_V` | 当前步有监督的视觉目标 token 数。 | 检查视觉监督是否出现。 |
| `train/active_L` | 当前步有监督的语言目标 token 数。 | 检查语言监督是否出现。 |
| `train/active_A` | 当前步有监督的动作目标 token 数。 | 检查动作监督是否出现。 |
| `train/time_V` | 当前步视觉有效目标的平均 flow 采样时间。 | 排查采样分布，不是运行耗时。 |
| `train/time_L` | 当前步语言有效目标的平均 flow 采样时间。 | 同上。 |
| `train/time_A` | 当前步动作有效目标的平均 flow 采样时间。 | 同上。 |

任务和数据来源的样本数不再写入 TensorBoard，仍保留在 `log.jsonl`。
`train/domain_trajectory` 不再重复输出，其值等于 `1 - train/domain_vqa`。

## 优化与性能：9 个

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `optim/lr` | 当前 optimizer step 学习率；当前配置从 1e-6 线性 warmup 5000 step 至 4e-4，之后保持不变。 | 检查学习率调度。 |
| `optim/grad_norm` | 梯度裁剪前的范数；当前默认裁剪阈值为 1.0。 | 观察梯度异常；高于阈值不自动等于故障。 |
| `performance/sec_per_step` | 本次启动后平均每步秒数，扣除已累计的验证耗时；仍包含训练循环内其他开销。恢复后从恢复点重新计算。 | 看长期平均速度。 |
| `performance/last_step_seconds` | 当前 step 耗时，分布式时取各 rank 最大值，单位秒。 | 看单步慢点。 |
| `performance/elapsed_seconds` | 本次启动以来的总秒数，包含初始化、数据准备与验证等。 | 看实际运行时间。 |
| `performance/validation_seconds` | 截至本次训练日志记录时，已完成验证的累计耗时，单位秒。 | 查看验证累计开销。 |
| `performance/samples_seen` | 本次启动或恢复后完成步数 × global batch；不是去重后的唯一数据数，也不是断点前后累计。 | 看样本曝光量。 |
| `memory/peak_allocated_gib` | 自训练开始重置统计后，所有 rank 中 PyTorch 已分配显存的历史峰值，单位 GiB。 | 观察实际张量分配峰值。 |
| `memory/peak_reserved_gib` | 同期所有 rank 中 PyTorch 缓存分配器保留显存的历史峰值，单位 GiB。 | 观察显存预留峰值和 OOM 风险。 |

`performance/samples_per_second` 不再重复输出，需要时可用 global batch 除以 `performance/last_step_seconds` 计算。

## 启动与文本：1 个标量 + 1 个文本

| 标签 | 类型 | 含义 |
|---|---|---|
| `startup/preflight_ready` | 标量 | 集群启动时 TensorBoard 事件写入和读回检查成功，值为 1；不表示训练已经开始或训练效果。 |
| `run/config` | 文本 | 当次实际配置的 JSON 快照，不是曲线。 |

## 核对代码

- 标量标签映射和验证筛选：`juice/train/tensorboard.py`。
- 训练记录、日志时机、计时及显存：`juice/train/trainer.py`。
- 任务定义、目标误差与任务 loss：`juice/train/vla.py`。
- 域比例和来源计数：`juice/train/mixed_data.py`。
- 固定留出与验证 loss 汇总：`juice/train/validation.py`。
- 本文配置：`training_submit/5090/configs/mixed_1b_4gpu_20k.yaml`。
