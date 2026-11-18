# 损失与指标

当前 `language_protocol=pre` 复用 JUICE 的图文目标，轨迹另加入动作目标。
条件和不参与的内容不计算生成损失；角色行为见 [架构](architecture.md)。

## 单模态目标

时间 t 从 0（噪声）走向 1（干净数据），模型预测干净特征：

```text
x_t = t × x_clean + (1 - t) × σ × ε
e = mean_channels(((predicted_clean - x_clean) / max(1 - t, 0.05))²)
L_M = sum(e × active_mask) / sum(active_mask)
```

没有有效目标时该项为零。V/L/A 的时间和噪声独立采样；
轨迹每条目标流共享一个时间，图文还支持 token 独立时间与 span 加噪，QA 答案窗口不使用这些 token 时间模式。
噪声、时间分布和权重的实际数值由 [TrainConfig](../juice/training/config.py) 与运行配置确定。

默认生成权重为 `lambda_img=1`、`lambda_txt=0.25`、`lambda_action=1`。
语言权重作用于语言损失，不改变 QA 编码，也不是将所有 loss 统一除以 2。

## 哪些位置参与

| 路径 | 监督位置 |
|---|---|
| 图文视觉 | 图像目标中加噪的 patch；已知 patch 不监督 |
| QA 语言 | 答案内容＋EOS；问题前缀不监督，窗口外尾部隐藏且不监督 |
| QA 窗口内 PAD | 单独的尾部项，默认 `qa_window_tail_weight=0.1` |
| Caption 语言 | 生成内容＋EOS；普通 PAD 不监督 |
| 轨迹视觉/语言 | 任务要求且有有效标注的目标位置 |
| padded 动作 | 有效时间步内全部模型通道，包括目标为零的 padding 通道 |

QA 的语言项为 `L_L = L_content+EOS + qa_window_tail_weight × L_PAD`。
异构动作模式按有效字段计数，与 padded 模式分母不同，不能直接套用其统计口径。

## 混训如何归约

当前混训 checkpoint 记录 `pre_vl_micro_trajectory_window_v1`：

- 图文域（配置键仍叫 `vqa`，也包含 caption）：每个 microbatch 内按模态有效 token 求均值，再对累积 microbatch 和 rank 平均。
- 轨迹域：在整个 optimizer step 的所有 microbatch 和 rank 中汇总各模态有效目标分母，再逐 microbatch 前向、反向。
- 域权重来自该步实际样本占比；caption 的视觉目标也贡献图文域损失。

```text
L_step = p_image_text × mean_micro(λ_V × L_V + λ_L × L_L)
       + p_trajectory × (λ_V × L_V_window + λ_L × L_L_window + λ_A × L_A_window)
```

两域等比例时 p 各为 0.5，这是混合比例，不是模态 loss 的通用 `/2`。
来源抽样权重、任务比例、模态 loss 系数分别控制不同事情，不重复乘同一个采样比例。
轨迹整步归约不会保留整个 step 的 GPU 计算图。

旧 `domain_window_v1` 和分开编码 QA 的协议不等同于当前目标。
图文仍按 microbatch 归约，改变 micro 可能改变有效 token 权重及任务分配；
不能声称当前混训在任意 micro 切分下都有完全相同的梯度。

## 曲线怎么读

| 指标 | 含义 |
|---|---|
| 训练 `loss` | 该 optimizer step 实际反向目标，含域比例和模态系数 |
| `loss_target_V/L/A` | 按有效目标统计的模态误差；L 包括加权 PAD 尾部项，不含 `lambda_txt` |
| `loss_task_<name>` | 对该任务有效目标归约后按模态系数加权；不是总训练 loss |
| 验证 `loss` | 固定留出集各域有效目标均值按域比例、模态系数组合 |
| `loss_txt_qa_tail` | 单独统计 QA 窗口内 PAD 的误差 |

训练图文的 micro 平均与验证的全留出集 token 平均不同，数值不要求逐点相同。
只比较使用相同协议、权重、数据和归约口径的曲线；loss 下降不等于 VQA 准确率或机器人成功率上升。
指标为零时先检查该窗口是否有对应目标，不能直接判定模型已学会该任务。

实现：[图文目标](../juice/training/objectives/loss.py)、[轨迹目标](../juice/training/objectives/vla.py)、
[混训归约](../juice/dataloader/mixed.py)、[验证](../juice/training/validation.py)。
