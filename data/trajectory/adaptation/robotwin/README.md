# RoboTwin

代码：`juice/dataloader/trajectory/robotwin/<来源ID>.py`。
全阶段接口与训练规则见 [robotwin.md](../../robotwin.md)，本页只记逐源表示/norm。

| 来源ID | joint | EEF7 | EEF8 | Norm |
|---|---:|---:|---:|---|
| robotwin1_0 | 双臂14 | 14 | 16 | HWM ALOHA v1，原生夹爪单位 |
| robotwin2_0 | 双臂14 | 14 | 16 | HWM ALOHA v2；夹爪 `(g-.5)/.5` |
| robotwin2_0_piper | 双臂14 | 14 | 16 | HWM Piper逐关节表 |
| robotwin2_0_ur5_wsg | 双臂14 | 14 | 16 | HWM UR5+WSG表 |
| robotwin2_0_arx_x5a | 双臂14 | 14 | 16 | HWM ARX-X5A表 |
| robotwin2_0_franka_panda | 双臂16 | 14 | 16 | HWM双Panda表，七关节不截断 |

所有来源state独立读取observed，再用同表示同参数归一化。
EEF8默认XYZ米、单位qwxyz不缩放、夹爪本源affine。
robotwin2_0已有训练集XYZ min-max；多来源pretrain也可显式加载逐源固定统计，
采用每来源/每臂/每XYZ轴min-max，no_state不注入state token；不是每轨迹归一化。
19来源全集统计已拟合并发布，不混用robotwin2_0的上下界；使用前仍需校验catalog和固定验证身份。入口和依据见RoboTwin手册。
全部EEF7 norm TODO，旧rotvec/π只保留实验兼容，不当正式依据。
必验：v1/v2夹爪单位、各本体TCP/URDF、双臂顺序、state/action锚点、clean/noise划分。
已有25源六类配方有界验收不等于全量媒体/仿真成功，后续走 [总流程](../README.md)。

当前验收：本类别6源各1条bucket实样的三表示、独立state、归一化反向和五任务通过。

独立接入中：[robotwin2_clean_2500](robotwin2_clean_2500.md) 正在转换 LMDB，尚未完成索引、归一化统计和发布。
