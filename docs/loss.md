# 损失函数与训练指标

当前 `language_protocol=pre` 复用 JUICE 图文目标，轨迹域在此基础上引入动作与任务目标。
仅对 `Target` 角色且在 `active_mask` 内的位置计算生成损失；`Condition` 与 `Inactive` 位置不计算生成损失（角色机制见 [架构](architecture.md)）。

## 1. 单模态 Flow Matching 目标

时间步 $t \in [0, 1)$（$t=0$ 为纯噪声，$t \to 1$ 为干净数据），模型直接预测干净特征 $\hat{x}_{\text{clean}}$：

```text
x_t = t * x_clean + (1 - t) * sigma * eps
e   = mean_channels(((predicted_clean - x_clean) / max(1 - t, 0.05)) ** 2)
L_M = sum(e * active_mask) / sum(active_mask)    # 无有效目标时记为 0
```

- **时间与噪声采样：** V / L / A 三个模态的时间步与噪声独立采样；轨迹域每条目标流共享一个时间步，图文域支持 token 独立时间步与 span 加噪（QA 答案窗口固定不使用 token 独立时间模式）。
- **可选设置：** `flow_time_weight_max=5.0` 将三模态时间权重截断到 5；轨迹 `action_time_distribution=beta_noise` 对动作噪声比例采样 `Beta(1.5, 1)` 并截断到 `0.999`。V/L 保持 logit-normal，默认动作时间也是 logit-normal。
- **动作时间分母下限：** `action_flow_time_floor` 默认为 `0.05`，可设为 `0.20`，使动作损失的时间权重在 `t >= 0.80` 时封顶为 25。若同时设置全局 `flow_time_weight_max`，取更严格的上限。此配置不改变 V/L 损失、EEF8 诊断口径或推理 ODE。
- **动作预测目标：** `action_prediction_target: x` 是默认值（历史 checkpoint 也按此解析）。`action_prediction_target: v` 仅让动作分支直接拟合 `a_clean - sigma_A * eps`，用无时间权重的 MSE，忽略动作 `floor` 和全局时间权重上限对 A 的影响。推理按 checkpoint 选择旧的 x-to-v 换算或直接用预测速度做 Euler 步；V/L 不变。续训必须沿用 checkpoint 的预测目标。
- **State 消融：** `state_dropout_prob=0.25` 在训练时逐样本屏蔽 state token；验证和推理仍使用完整 state。
- **默认模态权重：** `lambda_img = 1.0`、`lambda_txt = 0.25`、`lambda_action = 1.0`（实际配置以 [TrainConfig](../juice/training/config.py) 为准）。
  - *注：`lambda_txt` 仅加权语言损失项，不改变 QA 文本编码。*

## 2. 各路径监督掩码（Active Mask）

| 训练路径 | 参与监督的位置（`active_mask = 1`） | 屏蔽位置（不计损失） |
| :--- | :--- | :--- |
| **图文视觉** | 图像目标中被加噪的 patch | 已知条件 patch |
| **QA 语言** | 答案内容 + `EOS`（主项）；窗口内 `PAD` 单独计入尾部项（默认 `qa_window_tail_weight = 0.1`） | 问题前缀、答案窗口外的隐藏尾部 |
| **Caption 语言** | 生成文本内容 + `EOS` | 普通 `PAD` 位置 |
| **轨迹视觉 / 语言** | 当前任务要求生成且具备有效标注的目标位置 | 当前观测前缀、缺失标注或非目标槽位 |
| **Padded 动作** | 有效时间步内的全部模型宽度通道（含目标为零的尾部 padding 通道） | 超出有效时间步的时间维度 |
| **Padded EEF8 + `eef8_slot_mask`** | `action_dim_mask[B,H,16]` 标记的原生字段；每个有效时间步先对有效字段取均值，再按时间步归约 | 无效时间步和缺失臂，均不加噪、不参与监督 |

- **QA 语言损失公式：** $L_L = L_{\text{content+EOS}} + \text{qa\_window\_tail\_weight} \times L_{\text{PAD}}$。
- **异构动作口径：** 异构动作模式仅按有效物理字段计数作分母，与 `padded` 模式的统计口径不同，不可直接混比数值。

## 3. 多域混训归约协议（`pre_vl_micro_trajectory_window_v1`）

当前混训 checkpoint 使用 `pre_vl_micro_trajectory_window_v1` 归约协议（区别于旧版 `domain_window_v1` 与分离编码 QA 协议）：

```text
L_step = p_image_text * mean_micro(lambda_V * L_V + lambda_L * L_L)
       + p_trajectory * (lambda_V * L_V_window + lambda_L * L_L_window + lambda_A * L_A_window)
```

- **图文域（配置键名 `vqa`，含 Caption）：** 在每个 microbatch 内按模态有效 token 求均值，再跨累积 microbatch 与分布式 rank 取平均（Caption 的视觉生成目标一并计入图文域损失）。
- **轨迹域（整步窗口归约）：** 预先统计整个 optimizer step 内所有 microbatch 与 rank 的各模态有效目标总数作为全局分母，再逐 microbatch 执行前向与梯度累积（不保留整步跨 microbatch 计算图）。
- **权重正交性：** $p_{\text{image\_text}}$ 与 $p_{\text{trajectory}}$ 为当前步两域实际样本占比（如等比混训时各为 `0.5`）。来源采样权重、任务比例与模态 loss 系数各自独立生效，互不重复相乘。
- **Micro 切分敏感性：** 由于图文域采用 microbatch 内均值归约，调整 `micro_batch_size` 会微调有效 token 权重与微批次任务分配，不可假设不同 `micro` 切分下梯度严格等价。

## 4. 监控指标字典（TensorBoard & Validation）

| 指标名称 | 统计口径与含义 |
| :--- | :--- |
| **训练 `loss`** | 当前 optimizer step 实际反向传播的总目标（已包含域占比 $p$ 与模态系数 $\lambda$） |
| **`loss_V / L / A`** | 不含外部模态系数；训练沿用优化步归约口径，验证按域对有效目标位置归约（TensorBoard：`validation/<domain>/loss_<modality>`） |
| **`loss_task_<name>`** | 单个任务有效目标归约并乘以模态系数后的局部损失（非总训练 loss）；只有多模态任务再记录活跃的各模态分项 |
| **验证 `loss`** | 固定留出集上各域有效目标均值按域占比与模态系数组合的总损失 |
| **`loss_txt_qa_tail`** | 单独监控的 QA 答案窗口内 `PAD` 预测误差 |

- **曲线对比纪律：** 仅在协议版本、loss 权重、数据源及归约口径完全一致的前提下横向对比曲线；验证 loss 下降不代表 VQA 准确率或机器人成功率必然提升。某步没有有效目标时省略对应字段，而不是补零。历史 `loss_target_*` 的训练曲线与当前训练 `loss_*` 不是同一口径。

## 核心代码入口

- **图文目标计算：** `juice/training/objectives/loss.py`
- **轨迹目标计算：** `juice/training/objectives/vla.py`
- **多域混合调度与归约：** `juice/dataloader/mixed.py`
- **固定留出集验证：** `juice/training/validation.py`
