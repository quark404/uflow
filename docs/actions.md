# 动作表示、归一化与 State 契约

模型接收并预测连续动作空间特征：输入前按来源 adapter 执行表示转换与固定归一化，预测后按同一契约执行截断与反归一化。
各数据集的接入状态与可用表示见 [轨迹台账](../data/trajectory/README.md) 与 [RoboTwin 手册](../data/trajectory/robotwin.md)。

## 1. 动作表示与 Padding 契约

| 表示类型 | 单臂物理字段 | 双臂有效宽度 | 说明与转换约束 |
| :--- | :--- | :--- | :--- |
| **`joint`** | 来源定义的关节角 + 夹爪 | 取决于机器人自由度 | 保留原生关节顺序与极性 |
| **`EEF7`** | `XYZ` + 旋转向量（Axis-Angle）+ 夹爪 | `14` | 旋转向量非 RPY；需绑定对应 URDF/FK 与坐标系转换 |
| **`EEF8`** | `XYZ` + 四元数（`qwxyz`）+ 夹爪 | `16` | 需绑定对应 URDF/FK 与坐标系转换；禁止沿用旧 HWM TCP 槽位顺序 |

- **语义显式声明：** `absolute` / `delta` 模式、控制频率及夹爪开合极性均由来源 adapter 显式定义（严禁根据张量形状猜测，严禁通过截断将双臂动作伪装为单臂）。
- **Padding 机制：**
  - `action_mode=padded`：保留原生动作并尾部补零至模型配置的 `action_dim`（如 `32`，仅作模型入口宽度配置，非通用物理自由度）；`fixed` 模式要求各来源严格对齐布局。
  - Padding 仅作维度对齐，不改变物理语义；推理反转换时先按有效宽度截回，再执行来源反归一化。

## 2. 固定归一化规范

训练与推理必须绑定同一版本的离线统计参数（严禁按单条轨迹或单次 batch 动态拟合，严禁将验证集 episode 纳入统计）：

| 训练路线 | 归一化参数与计算方式 |
| :--- | :--- |
| **ABC / Joint（HWM Affine）** | 使用已登记来源的固定 `scale` / `shift` 参数，按来源隔离，禁止跨机器人套用 |
| **RoboTwin Pretrain（EEF8）** | 按 `(来源, 机械臂本体, 左右臂, XYZ 轴)` 维度基于训练集固定 `min/max` 映射至 `[-1, 1]`（**不做裁剪**）；四元数执行单位化；夹爪使用本源参数 |
| **Posttrain / 其他表示（如 EEF7）** | 必须加载各自独立验收的统计表，严禁复用跨表示或未验收的 pretrain 统计表 |

- 具体统计表文件统一维护于 [normalization/](../data/trajectory/normalization/)，与来源、URDF 版本及 `validation_split` 身份绑定保存。

## 3. State 输入与 Checkpoint 兼容性

- **严格因果与时序隔离：**
  - `state_dim = 0` 时不注入观测 state；`state_dim > 0` 时仅注入当前时刻真实观测 state 与有效维度 mask。
  - **严禁**默认 `state[t] = action[t-1]`，**严禁**将未来动作标签伪装为输入 state。
  - `no_state` 模式下仍需读取原始关节数据用于前置 FK 计算，但这不会向模型注入 state token。
- **Checkpoint 契约绑定：** 动作表示、有效宽度、`action_dim`、`state_dim` 及归一化参数均随 checkpoint 持久化；契约变更后禁止直接 `--resume` 不匹配的权重。

## 4. 扩展接口与代码入口

- **可选实验接口：** 异构字段映射、冻结动作 Tokenizer 及预编码特征 manifest 保留为可选扩展接口（配置见 [configs/vla/](../configs/vla/)），非当前原始轨迹混训的默认路径。
- **核心代码入口：**
  - 表示与 FK 转换：`juice/dataloader/trajectory/common/representation.py`
  - 归一化与反归一化：`juice/dataloader/trajectory/common/normalization.py`
  - 动作契约与 Schema：`juice/model/action_schema.py`