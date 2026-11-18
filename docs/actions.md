# 动作、归一化与 state

模型读取连续动作。先按来源转换表示并归一化，再进入动作支路；预测后按同一契约反转换。
当前来源能力和准备状态见 [轨迹台账](../data/trajectory/README.md)、[RoboTwin](../data/trajectory/robotwin.md)。

## 表示不是仅改变维度

| 表示 | 单臂字段 | 双臂宽度 |
|---|---|---|
| joint | 来源定义的关节值＋夹爪 | 由机器人关节数决定 |
| EEF7 | XYZ＋旋转向量＋夹爪 | 14 |
| EEF8 | XYZ＋四元数 qwxyz＋夹爪 | 16 |

关节转 EEF 使用对应机器人 URDF/FK、关节顺序及坐标系。
EEF7 的旋转向量不是 RPY；旧 HWM TCP 槽位顺序也不能直接当作本项目 EEF 顺序。
absolute/delta、控制周期和夹爪极性由来源 adapter 明确，不根据形状猜测。
双臂动作不能靠截断变成单臂动作。

`action_mode=padded` 保留原生动作并尾部补零到 `action_dim`；fixed 模式要求相同布局。
32 是一种模型宽度配置，不是所有来源的自由度，也不是所有 checkpoint 的固定宽度。
padding 不统一物理语义，预测后的原生截回也不执行坐标转换。

## 固定归一化

训练和推理使用同一版本的来源参数，不能在每条轨迹或每个 batch 重新拟合。

| 路线 | 参数依据 |
|---|---|
| ABC / joint HWM affine | 已记录来源的 HWM scale/shift，不能套到其他机器人 |
| RoboTwin pretrain EEF8 | 来源×机械臂本体×左右臂×XYZ 轴的训练集固定 min/max |
| Posttrain / 其他表示 | 使用对应已验收表；不能复用不匹配的 pretrain 表 |

EEF8 XYZ 用中点和半范围映射到 [-1,1]，不裁剪；四元数单位化，不额外做 XYZ 的 affine；
夹爪使用本源参数。不同机械臂即使位于同一地区，也分别统计。
统计排除固定验证 episode，参数与来源、URDF 和留出身份一起保存。
具体数值只在 [normalization/](../data/trajectory/normalization/) 维护；
EEF7 新统计仍需单独验收，不能因 EEF8 可用就认为 EEF7 全量归一化已完成。

## state 与兼容边界

`state_dim=0` 不输入 state 条件；启用时只使用当前观测，不能将未来动作标签伪装成 state。
动作与 state 的时序和归一化契约必须明确，不能默认 `state[t]=action[t-1]`。
no-state 训练仍可能需要原始关节做 FK，这不等于向模型注入 state。
动作布局、宽度、表示、state 维度和归一化写入 checkpoint；变更后不能直接 resume 不匹配权重。

## 实验接口

异构字段、冻结动作 tokenizer、预编码特征 manifest 保留为可选接口，不是当前原始数据混训的默认读取方式。
配置见 [configs/vla/](../configs/vla/)；接入前需检查真实数据重建、mask 和归约，接口单测不代表闭环质量通过。
核心实现：[表示转换](../juice/dataloader/trajectory/common/representation.py)、
[归一化](../juice/dataloader/trajectory/common/normalization.py)、[动作契约](../juice/model/action_schema.py)。
