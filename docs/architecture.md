# UFlow 架构与训练流程

UFlow 使用一个多模态骨干 MM-RiT，处理视觉 `V`、语言 `L` 和动作 `A`。任务决定哪些内容是已知的 **condition**，哪些是要生成的 **target**。模型在连续特征空间中学习去噪：给定干净条件和带噪目标，预测目标的干净特征。

```text
原始数据                 编码和任务构造              MM-RiT                  输出
图像 ──视觉编码器──→ V 特征 ──┐
文本 ──语言编码器──→ L 特征 ──┼→ 按任务区分 condition / target
动作 ──数据源归一化→ A 序列 ──┘       │
                                      ├→ target 加噪 ─┐
                                      └→ condition ───┴→ 联合注意力 → 预测干净 V/L/A
                                                                    │
                     训练：与干净 target 比较，计算 loss ←───────────┤
                     推理：多轮去噪 → 图像 / 文本 / 动作解码 ←───────┘
```

图像和文本编码器在训练时冻结；可训练的输入投影、MM-RiT 骨干及输出头负责学习任务。下文尺寸以常用 SigLIP2、Flan-T5-small 和 RoboTwin EEF8 为例，实际大小以训练配置和 checkpoint 为准。

## 1. 三种模态如何进入模型

| 模态 | 输入处理 | 进入骨干前的表示示例 |
|---|---|---|
| 视觉 V | 图像处理至 `224×224`，经冻结的 SigLIP2 编码，对每个 patch 特征做 LayerNorm | `[B, 256, 1152]`，256 个视觉 token |
| 语言 L | tokenizer 转成 token，经冻结的 Flan-T5-small 编码，特征除以 `0.2` | `[B, 128, 512]`，包含内容、EOS 和 padding 位置 |
| 动作 A | 按数据源约定转换表示并归一化，构造长度为 `H` 的动作序列 | 双臂 EEF8、`H=16` 时为 `[B, 16, 16]` |

`B` 是 micro batch 大小。动作维度由配置决定：双臂 EEF7 为 14 维、EEF8 为 16 维；异构数据混训也可以补零至 32 维，不能认为所有 checkpoint 都是 32 维。`H` 是动作序列长度，不是去噪轮数。

进入骨干时，三路特征分别投影到同一个 `hidden_size`：视觉使用线性投影并加入二维位置编码；语言经过 `512→128→hidden_size` 的瓶颈投影及文本预处理层；动作由 ActionAdapter 线性层或 MLP 投影。**拼接的是投影后的 token 序列，不是把原始图像、文字和动作数值直接拼在一起。**

### 可选的 state

启用 `state_dim` 时，当前观测 state 按对应数据源的契约归一化，与字段有效性 mask 拼接后投影成 **一个额外 token**，放入动作支路作为干净条件。它参与注意力，但不加噪、不计算 state loss。未启用 state 的 checkpoint 没有这个投影，不能在推理时直接添加。

例如当前 RoboTwin EEF8 配置可使用 16 维双臂 EEF8 state 与 16 维双臂 EEF8 action；两者分别使用各自记录的归一化契约。其他来源的状态和动作时间对齐由对应 adapter 定义。

## 2. condition 与 target 如何构造

轨迹任务先在时间点 `k` 取当前图像 `V_k` 和英文任务指令 `L_instruction`，再根据任务选择未来帧、末帧、动作或子任务语言作为条件或目标。动作窗口请求 `k+1` 到 `k+H` 的标签，越过轨迹末尾的位置用 mask 标记无效；标签的物理含义和源数据对齐由 adapter 决定。`L_instruction` 和待生成的 `L_plan` 是不同字段。

| 任务 | 干净 condition | 要生成的 target |
|---|---|---|
| `action_policy` | `V_k + L_instruction` | `A_chunk` |
| `world_model` | `V_k + L_instruction + A_chunk` | 未来帧 `V_(k+H)` |
| `world_model_no_language` | `V_k + A_chunk` | `V_(k+H)` |
| `inverse_dynamics` | `V_k + L_instruction + V_(k+H)` | `A_chunk` |
| `goal_prediction` | `V_k + L_instruction` | 任务末帧 `V_goal` |
| `joint_va` | `V_k + L_instruction` | `V_(k+H) + A_chunk` |
| `joint_la` | `V_k + L_instruction` | `L_plan + A_chunk` |
| `joint_lv` | `V_k + L_instruction` | `L_plan + V_(k+H)` |
| `joint_lva` | `V_k + L_instruction` | `V_(k+H) + L_plan + A_chunk` |

其他已定义任务见 [任务实现](../juice/training/objectives/vla.py)。是否实际训练某个任务取决于配置、采样权重和数据是否具有所需标注；没有对应子任务语言标注时不能构造 `L_plan` 监督。配置 state 时，它可作为这些任务的额外条件。

### 示例：`V + L → A`

以当前图像和任务指令预测未来 16 步双臂 EEF8 动作为例：

1. 当前图像编码为 `V_k`，指令编码为 `L_instruction`，两者保持干净。
2. 真实未来动作序列 `A_chunk` 归一化后，采样噪声时间和高斯噪声，得到带噪动作 `A_τ`。
3. 把干净 `V_k`、干净 `L_instruction`、带噪 `A_τ`、时间及任务标识送入 MM-RiT。
4. 动作输出头预测干净动作 `Â_chunk`，只计算动作目标的 loss；V/L 是条件，不计算它们的生成 loss。

### 示例：`V + L → V + A`

输入仍是干净的当前图像和任务指令，但目标同时包括未来图像特征和动作序列。训练时对 `V_(k+H)` 和 `A_chunk` **分别采样时间与噪声**，一起送入骨干，分别预测干净未来图像特征和干净动作，并计算 `L_V + L_A`。两路目标通过联合注意力相互影响，不是两个独立模型依次生成。

## 3. 条件、噪声和模态如何交互

轨迹路径中，当前图像和指令分别作为独立的干净 token 组，前置到视觉和语言支路；未来视觉和语言目标在各自支路的目标位置。角色 embedding 区分前置条件与目标位置；已知动作或已知未来图像等额外条件以干净状态进入对应目标支路。

```text
语言侧：[指令 condition | 语言目标位置 | V 时间 token | L 时间 token | A 时间 token]
视觉侧：[当前图像 condition | 视觉目标位置]
动作侧：[动作位置 | 可选 state token]
                              ↓
          各支路分别生成 Q/K/V，按「语言侧、视觉侧、动作侧」拼接
                              ↓
                    一次双向联合注意力
                              ↓
            按模态拆回 → 各自输出投影与 MLP → 下一层
```

- 每个 JointBlock 中，V/L/A 有各自的 Q/K/V、输出投影和 MLP，但共同参与一次注意力，因此动作 token 可以读取图像、指令以及其他可见目标的信息。
- 每种模态有独立的时间 embedding；任务 embedding 加到时间 token 上，告诉模型当前是什么任务。默认每个模态有 4 个时间 token，具体以骨干配置为准。
- 条件的时间为 `1`、输入保持干净；目标位置携带各自的噪声时间。未使用的目标组置零并由 mask 隐藏，生成位置对注意力可见；有效性 mask 决定哪些位置参与 loss。
- “条件保持干净”指每轮输入不被采样器加噪或更新；它进入 Transformer 后的中间表示仍会通过注意力发生变化。

最后，骨干按模态拆分输出，去掉前置 condition 和 state 位置，再通过各自输出头预测 **干净视觉特征、语言特征和归一化动作**。此时还不是最终像素、文字或可执行机器人命令。

## 4. 训练时如何加噪和计算 loss

使用 `τ` 表示噪声时间，与轨迹帧序号 `k` 区分。时间方向为 `τ=0` 纯噪声、`τ=1` 干净数据。轨迹路径为每个目标模态独立采样时间和高斯噪声，同一模态目标组内共享该时间：

```text
带噪目标 x_τ = τ × x_clean + (1 - τ) × σ × ε，  ε ~ N(0, I)
模型预测 x̂_clean = MM-RiT(condition, x_τ, τ, task)
目标误差 e = (x̂_clean - x_clean) / max(1 - τ, 0.05)
```

默认噪声标准差为 `σ_V=1`、`σ_L=2`、`σ_A=1`，各模态的时间分布与噪声大小均可由配置调整。对有效目标位置计算上述误差的均方，并按模态加权：

```text
L_total = λ_V × L_V + λ_L × L_L + λ_A × L_A
```

默认系数为 `1 / 0.25 / 1`；某个模态不是生成目标时不产生对应 loss，条件也不计算生成 loss。例如仅预测动作时为 `L_A`，联合预测未来视觉和动作为 `L_V + L_A`。这是带时间缩放的速度空间误差，不是直接对干净动作做普通 MSE。具体有效位置及混训归约规则见 [loss 说明](loss.md)。

**轨迹训练一次前向对每个目标模态各采样一次噪声时间，并不对每个训练样本执行完整的多轮去噪。** 编码后的 micro batch 经过前向、loss 和反向；累积配置数量的 micro batch 后，使用 AdamW 更新参数并更新 EMA。多卡时通过 DDP 同步梯度；验证不更新参数。

## 5. VQA 和 caption 如何处理

使用 `language_protocol=pre` 时，图文数据走单独的 V/L 任务路线，复用同一骨干，但不使用动作或 state：

- **VQA**：图像是干净条件；文本画布为 `[问题前缀 | 待生成答案窗口 | 隐藏尾部]`。问题前缀使用仅包含问题的编码，答案窗口加噪并预测，避免将真实答案泄漏给 condition。
- **caption / 图文生成**：可配置图生文、文生图或图文联合生成，分别决定图像和文本哪些保持干净、哪些加噪并计算 loss。

该图文路线的 condition 可以位于同一模态画布的不同位置；它与轨迹路径“额外前置图像/指令组”的组织方式不同。图文训练还支持按配置对 token 或 span 使用不同噪声时间，不能简单认为所有图文 token 必然共享一个时间。

## 6. 推理去噪与最终解码

推理时没有目标真值，先对需要生成的模态采样初始噪声，再重复执行骨干前向，逐步从噪声走向干净数据：

```text
第 i 轮：τ = i / N
速度估计 v = (x̂_clean - x_τ) / max(1 - τ, 0.05)
Euler 更新 x ← x + v / N
```

轨迹采样使用均匀时间网格；多个目标模态在同一次前向中预测，并在该轮同时更新。干净 condition 在整个采样过程中保持不变。采样步数 `N` 可配置：`sample_vla` 默认 25 步，RoboTwin 仿真常指定 20 步；这与动作 horizon、训练 optimizer step 都不是同一个概念。图文采样另支持 V/L 使用不同的时间网格和 shift。

| 输出 | 从特征到实际结果 |
|---|---|
| 图像 V | 预测得到图像特征；通过与视觉编码空间匹配的 RAE 图像 decoder，还原像素。 |
| 文本 L | 预测得到 T5 特征；VQA 使用匹配的 `ParallelTextHead` 得到各位置 token，再按首个 EOS 截取答案。 |
| 动作 A | 动作输出头得到归一化动作；按需要去除 padding、反归一化，再按机器人表示转换为可执行控制。RoboTwin EEF8 还需处理四元数并经 IK 转为关节控制。 |

图像 decoder 和文本 head 需要匹配的独立权重；只训练 policy 并不意味着相应 checkpoint 已具备可用的图像生成或 VQA 解码能力。机器人执行多少步后重新观测并预测由评测的 `execute_horizon` 决定，不一定等于完整动作 chunk。

## 7. 代码入口

- 模态编码与输出：[representations.py](../juice/model/representations.py)、[action.py](../juice/model/action.py)、[heads.py](../juice/model/heads.py)
- 骨干和跨模态注意力：[backbone.py](../juice/model/backbone.py)
- 任务与 loss：[vla.py](../juice/training/objectives/vla.py)、[pre_vl.py](../juice/training/objectives/pre_vl.py)、[loss.py](../juice/training/objectives/loss.py)
- 训练和验证：[engine.py](../juice/training/engine.py)、[validation.py](../juice/training/validation.py)
- 采样和解码：[vla_sampling.py](../juice/model/vla_sampling.py)、[sampling.py](../juice/model/sampling.py)、[pipeline.py](../juice/model/pipeline.py)
- 机器人实际执行：[仿真评测](../evaluation/simulation/README.md)
