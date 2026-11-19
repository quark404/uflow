# RH20T

代码：`juice/dataloader/trajectory/rh20t/<来源ID>.py`。

| 来源ID | joint | EEF7 | EEF8 | Norm |
|---|---:|---:|---:|---|
| rh20t_flexiv | 8 | 7 | 8 | 本源HWM |
| rh20t_flexiv_v2 | 8 | 7 | 8 | 本源HWM |
| rh20t_ur5 | 7 | 7 | 8 | 本源HWM |
| rh20t_ur5_v2 | 7 | 7 | 8 | 本源HWM |
| rh20t_franka | 8 | 7 | 8 | 本源HWM |
| rh20t_kuka | 8 | 7 | 8 | 本源HWM |
| rh20t_kuka_v2 | 8 | 7 | 8 | 本源HWM |

全部为单臂；joint列含末维夹爪，每源独立URDF/关节顺序和HWM scale/shift。
EEF8默认XYZ米、qwxyz原样、夹爪本源affine；各源XYZ统计/全部EEF7 norm TODO。
主视角按meta排除wrist_cam；逐帧time_shift只在绝对偏差<200ms时有效。
必验：相机时间偏差mask、v1/v2本体/TCP、夹爪单位、state锚点。
实体标定未确认不能假定与其他Panda同embodiment；走 [总流程](../../README.md)。

当前验收：7源各1条bucket实样的三表示、独立state、归一化反向和五任务通过。
