# RoboTwin Action 训练与抖动：Review

## 当前结论

- 这次 `adjust_bottle` 闭环使用的是 **policy 20k、无 state、EEF7 绝对动作**模型，输入只有主视角图像和英文指令，预测未来 16 帧双臂动作。
- 训练有 action flow-matching loss，但**没有单独约束相邻动作平滑或新旧动作块一致**。loss 下降不等于闭环动作一定平滑。
- EEF7 的归一化是针对该表示配置的：位置用米、旋转向量除以 π、夹爪使用 HWM 对应机器人参数。**不是 HWM 对 EEF7 的一套原样复用配置**。
- 已确认训练标签存在 rotvec 的 ±π 表示跳变，且模型服务输出存在动作往返；但还不能确定抖动由 loss、归一化、无 state、随机采样或执行链中哪一项造成。

本页以 `robotwin2_no_state_policy_vs_all_183147_897291/policy/smoke` 的冻结训练配置及源码为准，并核对当前对应源码与冻结版一致；仿真为 `adjust_bottle/demo_clean`、seed 100001、model 权重、Euler 20 步、执行 16 帧/块。完整的预测与执行对照见 `eef7-diagnosis.md`。HWM 对照的是本机 `hwm` 的 commit `6330da1f`，不同模型和配置可能有不同做法。

## 1. Action loss 怎么算

训练任务是 `V_t + L → A_(t+1:t+16)`。动作来自观测关节经 FK 转换后的绝对末端位姿，每臂 `[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]`；双臂共 14 维，尾部补零至 **16 维**，不是 32 维。

对归一化后的动作 `a`，每个样本独立采样一个时间 `t = sigmoid(N(0, 1))`，整个动作块共享该时间；采样噪声 `ε ~ N(0, I)`，输入 `a_t = t·a + (1-t)·ε`。模型预测干净动作 `â`，loss 对有效时间帧和 16 个通道平均：

```text
L_A = mean(((â - a) / max(1 - t, 0.05))²)
L_total = 1.0 × L_A
```

这里是用干净值预测误差构造的**速度空间 flow loss**，不是直接的物理位置误差；分母限制避免 `t` 接近 1 时数值无限放大。补零的后 2 维也参与 loss；日志另记 native 和 padding 两部分。相同归一化误差下各通道等权，**没有位置、姿态、夹爪的独立权重，也没有平滑项或 SO(3) 姿态误差项**。这个目标鼓励预测示范动作，但不直接保证相邻帧、相邻块或闭环执行平滑。

policy 固定验证集 100 条轨迹各一个窗口：第 1000 步验证 `loss_A=0.7299`，第 20000 步 `0.0598`；最后 native `0.0681`、padding `0.00185`。说明该验证目标下降，但它包含随机时间和噪声，**不是最终采样动作的厘米误差，也不是任务成功率或平滑指标**。

多任务那版也没有 state：`action_policy`、`joint_va` 对动作计算 `L_A`；`world_model` 和 `world_model_no_language` 把动作作为干净条件、预测视觉；`goal_prediction` 只预测视觉。本次分析的视频用的是纯 policy 版本，不能拿多任务 loss 解释该视频。

实现：`juice/training/objectives/vla.py`、`juice/training/objectives/loss.py`、`juice/dataloader/vla.py`；具体训练配置保存在该次运行的 `recipe/train.yaml`。

## 推理：动作如何去噪

仿真使用固定 **20 次 Euler 步**生成一个长度 16 的动作块。先对整个 `[16, 16]` 归一化动作张量采样标准高斯噪声，然后在 `t=0, 0.05, …, 0.95` 依次调用模型，用当前动作、图像和语言预测干净动作 `â`，每次更新：

```text
v = (â - a_t) / max(1 - t, 0.05)
a_next = a_t + v / 20
```

完成后去掉两维 padding，再按 checkpoint 参数反归一化。20 是**去噪网络调用次数**，16 是**一个动作块的动作帧数**，不是同一个概念。每次新块重新采样噪声，服务的随机数生成器按种子初始化后连续推进，并非每次都重置为同一个噪声。

训练和推理使用相同的 `t=0` 噪声、`t=1` 干净动作方向、动作噪声尺度 `1.0` 和 `max(1-t, 0.05)` 约定；区别是训练每个样本随机选一个 logit-normal 时间做一次加噪预测，推理从噪声出发按均匀网格迭代，训练并未固定为 20 步。这是设定上的对应，不等于已经验证 20 步质量最佳。时间采样分布与推理时间网格也不同。

仿真服务通过 `--steps 20` 设置，默认也是 20；本次使用的元数据记录 `sampler=euler`、`action_num_inference_steps=20`。客户端可传 `num_ddim_steps` 覆盖步数，但它只是兼容字段名，实际仍是 Euler，不是 DDIM。`--seed` 控制服务随机数初始种子；环境 seed 和模型采样 seed 是两回事。步数改变会同时改变离散误差和耗时，还需注意：多于 20 步时末段多个时间点会触及 `0.05` 分母下限，因此不能假设增加步数就一定更好。尚未做步数与抖动的对照。

实现：`juice/model/vla_sampling.py`、`deployment/model_server/policy.py`、`deployment/model_server/serve.py`。

## 2. EEF7 归一化与 HWM 对照

这次 checkpoint 的每臂归一化，公式均为 `normalized = (raw - shift) / scale`，不裁剪：

| 通道 | scale | shift | 含义 |
|---|---:|---:|---|
| x、y、z | 1 | 0 | 原始米值不缩放 |
| rotvec_x、y、z | π | 0 | 弧度除以 π |
| gripper | 0.5 | 0.5 | HWM RoboTwin ALOHA v2 夹爪参数 |

推理使用 checkpoint 保存的同一参数做反归一化；此前训练样本的归一化往返最大误差为 `1.19e-7`。这只说明数值回环正常，**不证明实际仿真坐标系、TCP 和时间对齐正确**。

需要注意隐含的物理权重：同一时间下，单轴位置误差 1 cm 对应归一化平方误差 `0.0001`；旋转向量单轴误差 0.1 rad 对应约 `0.00101`；夹爪原始误差 0.1 对应 `0.04`。这只是举例，不代表实际各通道对总 loss 的贡献；但说明等权 MSE 在物理单位下并不等权，需要测量各通道误差和实际贡献。

HWM 的 RoboTwin 配置提供每个**关节和夹爪**的 scale/shift；其 `joint_state` 路径对每个关节通道做仿射变换。另一条 `robot_state` 路径使用每个 slot 的 `[scalar, xyz, qw, qx, qy, qz]`，仅对 scalar 通道应用对应参数，位置和四元数不经该仿射变换。HWM 当前 `fastwam_midtrain` 示例选 `joint_state` 并启用 state。我们复用了该本体的 FK/夹爪参数及仿射形式，但 **rotvec/π 是 uflow 的 EEF7 设计，不能说完整对齐 HWM 的 EEF7 归一化**；HWM 有多个框架，也不能把此示例推广为全部 HWM 训练。

RoboTwin 原始每臂的 6 个关节通过 HWM 的 URDF 正向运动学转为 TCP 的位置和姿态，原始夹爪开合值单独拼接，得到 `[x,y,z,rotvec_x,rotvec_y,rotvec_z,gripper]`；双臂共 14 维，训练时再补 2 维到 16。关节坐标本身不再存在 EEF7 中，因此不能把关节各维的归一化参数直接用于 TCP 坐标。表中的 `1` 是保留位置米值的 scale，不是数据范围；`π` 是我们自行选择的旋转缩放；`0.5/0.5` 来自 HWM 对应的夹爪参数，并非从这次 EEF7 数据拟合。此前如果称整个方案为“HWM 归一化”并不准确。

HWM 的完整 `robot_state` 有每个 link 的 8 维 slot，不等于我们的 EEF7；只取 TCP slot 与我们的 EEF8 在字段顺序调整后可作对照，但不等于复现完整 `robot_state`。是否改用 EEF8 或重新拟合 EEF7 归一化，需要新训练并对照实验；不能直接改旧 checkpoint 的输入输出含义。

特别风险：rotvec 在 ±π 附近可用两个相差近 2π 的向量表示近乎相同的真实姿态；归一化后相差仍接近 2，而当前 loss 将其视为普通数值差。此前 120 条分层样本中 109 条出现过表示跳变；这是样本结果，不是全量比例。它可能使学习更困难，但还没有证明是这次抖动的原因。

已添加新训练可选参数 `--eef7-unwrap`：对每个 action 窗口、每只手臂选择与上一帧最近的等价旋转向量，首帧保持原值；仅改变表示，不改变物理姿态、位置和夹爪。已有轨迹中一对截断至四位小数的 rotvec，差距由约 `6.2813` rad 降至 `0.00338` rad；除以 π 后由约 `1.9994` 降至 `0.00108`。该选项可能使向量超过 ±π，现有归一化不裁剪。**它只保证窗口内尽量连续，不保证不同窗口首帧或推理动作块之间连续，也不是平滑 loss**。默认关闭，旧模型及正在进行的评测不受影响；启用后必须新训练，checkpoint 会记录该配置并阻止与旧配置直接续训。

实现：`juice/dataloader/trajectory/robotwin/dataset.py` 定义训练表示与归一化，`common/conversion.py` 做 FK，`common/normalization.py` 执行 affine；HWM 对照为 `starVLA/config/holobrain_data_configs/config_robotwin_dataset.py`、`starVLA/dataloader/holobrain_scale_shift.py` 和 `starVLA/dataloader/holobrain_dataset/starvla_sample_transform.py`。

## 3. State 与 action 的关系

EEF8+state 的训练/评测核查和固定条件来源对照见
`evaluation/.result/robotwin/state_source_compare_20261113_131811/README.md`。
单条轨迹中，将评测 state 从实际 qpos 换成 drive target 未改善初期夹爪转向，
两组均未完成任务；原始数据来源语义仍需确认历史采集版本。

| 情况 | 实际行为 |
|---|---|
| 本次 policy 20k 和 all-tasks 20k | 均为 `state_dim=0`，每个训练样本都不输入 state；不是随机有时给、有时不给 |
| 训练显式启用 `--state joint/eef7/eef8` | 每条轨迹读取当前帧 `t` 的 observed state，按 state 自身表示归一化，补齐至 16 维并携带有效维 mask；缺失有效 state 会报错 |
| 启用 state 的混合训练中无 state 的 VQA/caption | 零值和全 false mask，模型隐藏该 state token；这不是对轨迹 state 做随机 dropout |
| 推理与仿真 | 已支持匹配的 EEF8 state checkpoint；当前默认读取仿真实际关节并经训练 URDF FK 得到 EEF8。与训练 LMDB 的关节来源语义存在待核查差异，见 `evaluation/.result/robotwin/first_32_actions_state_audit_20261113/STATE_ALIGNMENT.md` |

启用时，state 和有效位 mask 拼接后投影成一个干净 condition token，不加 flow 噪声、不作为预测目标、不单独计算 state loss。它可和不同轨迹任务一起作为条件，是否预测 action 仍由任务决定；`world_model` 中的未来 action condition 与当前 observed state 是不同输入。

当前样例的 recipe 中可能看到 `representations.state: joint`，那是转换适配器使用的表示配置，**不是证明训练启用了 state**：以 `train.yaml` 的 `state_dim=0`、source 中无 `state_normalization` 和服务元数据 `proprio_enabled=false` 为准。HWM 的样本适配器默认可包含历史 state，QwenPI 接收到 state 时传入 action head；具体仍由训练配置和模型决定，并非所有 HWM 模型必然使用。

实现：`juice/dataloader/trajectory/tasks.py`、`juice/dataloader/trajectory/loader.py`、`juice/dataloader/vla.py`、`juice/model/backbone.py`、`juice/model/vla_sampling.py`。

## 4. 下一步如何定位

1. **先查模型输出而非盲目改 loss**：固定训练/验证帧、指令与动作标签，记录最终采样 EEF7 的位置、SO(3) 姿态和夹爪误差，分别统计活动臂、静止臂、块内及块边界；比较表示跳变附近和其他窗口。
2. **量化采样随机性**：同一图像与指令多次不同噪声种子推理，比较每帧和动作块输出；当前每次生成从新噪声开始，不能仅凭固定一次 seed 判断随机性贡献。
3. **复核训练与仿真一致性**：固定动作检查归一化、坐标系、TCP、左右臂、图像预处理和 `t/t+1` 对齐，再区分模型误差与执行误差。
4. **再做单变量对照**：分别评估旋转表示/姿态 loss、分通道权重、时间平滑、state 输入；不能直接给无 state 模型临时加输入。每项固定数据、训练和评测条件，不预设一定有效。

目前这些是排查方向，尚未做上述消融或证明任何一项为根因；不应直接修改成功阈值、声称已经解决抖动或将单条结果推广为总体表现。
