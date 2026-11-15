# uflow 架构

uflow 用一个 MM-RiT 骨干处理视觉 V、语言 L 和动作 A 的连续 Flow Matching。
任务决定哪些输入是**干净 condition**、哪些是**待生成目标**；state 是可选的干净上下文，
不是第四个生成模态。本文描述当前代码，具体尺寸和启用任务以训练配置、checkpoint 为准。

## 1. 数据到模型

```text
bucket LMDB / 已发布 catalog
  → 按来源 adapter：相机、英文描述、动作/state 对齐、归一化
  → 任务窗口：condition / target / horizon / 有效性 mask
  → 冻结编码器 + 连续动作投影
  → MM-RiT：各模态独立参数，共享联合注意力
  → 干净 V/L/A 预测 → Flow loss 或迭代采样
```

图文与轨迹共用 [训练引擎](../juice/training/engine.py)，不按来源复制训练器；
来源字段与任务规则解耦，代码归属见 [项目布局](layout.md)。

| 输入 | 模型中的表示 | 当前 RoboTwin 30k 两版 |
|---|---|---|
| V | 冻结 SigLIP2 patch 特征，逐 patch 无参数 LayerNorm | 主视角 224×224 → 256×1152 |
| L | 冻结 Flan-T5-small hidden states，除以 0.2 | 128×512，含内容/EOS mask |
| A | 来源归一化后的连续动作，投影到骨干宽度 | 双臂 EEF8，16×16：horizon16、每步16维 |
| state | 当前观测向量与字段 mask 拼接后线性投影 | no-state：不启用；state：16维 → 一个 token |

这两版骨干为 `hidden_size=1280 / depth=16 / heads=20`，仅训练 `action_policy`。
通用混训配方可以补零到32维，但 **32不是固定接口，更不是本次checkpoint的动作宽度**。
joint / EEF7 / EEF8 分别使用来源契约；双臂 EEF7 是14维，EEF8是16维，不是单臂。
视觉/文字输出仍是特征，不直接等于像素、文本或可执行机器人命令。

## 2. condition 如何进入骨干

[MM-RiT](../juice/model/backbone.py) 为 V/L/A 分别设置投影、Q/K/V、输出和 MLP。
每个 JointBlock 将三组 Q/K/V 合并，执行一次**双向联合注意力**，再按模态拆回，
因此动作可同时利用当前图像、指令、可选state和其他生成中的模态，不是三个独立网络。

- **当前图像/指令**：轨迹路线将它们作为独立的干净 token 组前置到 V/L；
  时间固定为1，角色 embedding 区分 condition 与 future V / plan L 目标。
- **任务指定的额外condition**：例如已知动作 A 或未来图像 V，保持干净且不计预测loss。
  同一物理模态可以因任务不同而成为输入或输出。
- **任务和时间**：objective embedding 标识任务；每模态有时间 embedding、
  token-wise时间投影和时间token。`t=0` 为纯噪声，`t=1` 为干净数据。
- **缺失与mask**：未使用的目标组置零并隐藏；缺失标注不是有效的零标签。
  生成窗口对注意力保持可见，不通过真实答案/plan长度泄漏目标信息。

### 可选 state

`state_dim>0` 时，`[归一化state值, bool字段mask]` 投影成一个干净上下文token，
附加到动作支路，参与联合注意力；输出时移除，**不加噪、不计算state loss**。
模型启用但未提供state时该token被mask掉；代码没有自动随机“有state/无state”切换。
`state_dim=0` 则完全没有该投影/token，不能向no-state checkpoint临时添加state。

训练取窗口起点的观测state，动作取未来chunk；当前 RoboTwin标签来自未来观测关节目标，
再按所选表示转换。其他来源的时间对齐由adapter决定，不能统一假定state等于上一帧action。
EEF8仿真用实际观测关节做同URDF FK，得到物理EEF8，再用checkpoint的
`state_normalization`归一化；不是使用未执行的关节控制目标。动作反归一化使用动作契约。

## 3. 轨迹任务如何切换

以下 `V_k` 是当前图像，`V_(k+H)` 是未来帧，`A_chunk` 是未来H步动作；
`L_instruction` 与待生成 `L_plan` 是不同字段，不能混用。
所有任务均可叠加配置允许的观测state，state不改变生成目标。

| 任务ID | 干净condition | 生成目标 |
|---|---|---|
| `action_policy` | V_k + L_instruction | A_chunk |
| `world_model` | V_k + L_instruction + A_chunk | V_(k+H) |
| `world_model_no_language` | V_k + A_chunk | V_(k+H) |
| `inverse_dynamics` | V_k + L_instruction + V_(k+H) | A_chunk |
| `goal_prediction` | V_k + L_instruction | 任务末帧 V_goal |
| `joint_va` | V_k + L_instruction | V_(k+H) + A_chunk |
| `joint_la` | V_k + L_instruction | L_plan + A_chunk |
| `joint_lv` | V_k + L_instruction | L_plan + V_(k+H) |
| `joint_lva` | V_k + L_instruction | L_plan + V_(k+H) + A_chunk |

完整任务定义在 [vla.py](../juice/training/objectives/vla.py)。
任务必须具有所需标注；没有分段英文plan的轨迹不能凭空生成LA/LVA监督。
仅policy训练时虽使用V/L编码和骨干参数，**预测loss只有A**，不是同时监督V/L/A。

## 4. 训练加噪与loss

每个目标模态独立抽取logit-normal时间 `t_m` 和高斯噪声；同模态组内共享时间。
V/L/A各自的时间分布参数独立配置，不存在“A没有自己的t”的情况。
默认噪声标准差为V=1、L=2、A=1；clean condition始终不加噪。

```text
x_m(t_m) = t_m · x_m_clean + (1 - t_m) · σ_m · ε_m
模型输出  x̂_m_clean
误差      e_m = (x̂_m_clean - x_m_clean) / max(1 - t_m, 0.05)
L_total   = λ_V L_V + λ_L L_L + λ_A L_A
```

`L_m` 为有效目标的速度空间MSE，不是简单的未加权clean action MSE。
默认权重1 / 0.25 / 1；只累积任务启用的目标，condition不计loss。
混训按整步有效目标计数归约，避免micro分组改变权重，细节见 [loss](loss.md)。
连续padded模式在有效时间步内监督模型全部动作维，包括零padding；异构字段模式另有逐维mask。
当前16D EEF8等于原生宽度，没有补零通道；四元数分量loss也不等于物理旋转角误差。

## 5. 推理如何去噪

[轨迹采样器](../juice/model/vla_sampling.py) 先编码condition，再为目标V/L/A各自生成新噪声。
目标真值只用于指定形状，不能作为已知输入。
每轮一次骨干前向**同时更新所有目标模态**；condition始终固定，不按L→V→A顺序串联。

```text
第 i 轮：t = i/N，Δt = 1/N
x_m ← x_m + Δt · (x̂_m_clean - x_m) / max(1 - t, 0.05)
```

轨迹推理所有目标使用同一均匀进度，训练则独立抽取时间；两者共用混合路径和速度定义。
当前仿真指定 `N=20`：一次动作chunk需要20次去噪前向；horizon16是chunk长度，
与去噪轮数、optimizer训练step不同。执行16个动作后重新观测并生成下一chunk。
输出截回原生宽度，按checkpoint反归一化；EEF8还需四元数单位化/连续性处理、
转换和IK才能执行。去噪本身不保证动作平滑或任务成功。

## 6. VQA / caption 与验证的区别

`language_protocol=pre` 的图文batch走 [pre_vl](../juice/training/objectives/pre_vl.py)，
复用骨干的V/L路线，不强行套轨迹plan接口，也不监督A/state。
VQA使用干净图像和question-only前缀特征，固定答案窗口加噪，尾部mask；
真实答案不进入干净问题condition。caption可采用i2t / t2i / joint配比。

图文推理走 [pipeline](../juice/model/pipeline.py) / [sampling](../juice/model/sampling.py)，
允许V/L使用不同shift时间网格，不能将其描述成与轨迹完全相同的均匀采样。
语言特征需要匹配且已训练的text head解码成token，再按EOS得到答案；
图像特征需匹配图像decoder才能还原像素。仅policy权重不代表具有经过验收的VQA能力。

训练更新参数；[固定验证](../juice/training/validation.py) 对留出窗口在固定随机条件下
计算no-grad loss，不执行20轮机器人rollout；[仿真评测](../evaluation/simulation/README.md)
才生成动作、控制机器人并判任务成功。三种结果需分别分析。
