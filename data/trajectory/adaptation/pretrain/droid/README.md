# DROID

代码：`juice/dataloader/trajectory/droid/source.py`；39,481条已登记轨迹。

| 来源ID | joint | EEF7 | EEF8 | Norm |
|---|---:|---:|---:|---|
| droid | Panda关节7+夹爪1 | 单臂7 | 单臂8 | 固定HWM joint8 affine |

Observed state拼接 `joint_positions` 与独立 `gripper_position`，不能少最后一维。
skip_action仅mask对应目标帧，不压缩视频时间轴；该帧observed state仍可有效。
EEF8默认XYZ米、qwxyz不缩放、夹爪本源affine；XYZ统计/EEF7 norm TODO。
必验：skip位置、动作目标与state时间、外部ext1主视角、Panda TCP及夹爪尺度。
按 [总流程](../../README.md) 验收；接口扩展不自动把DROID加入RoboTwin训练。

当前验收：1条bucket实样的三表示、独立state、归一化反向和五任务通过；
skip mask另有离线回归，未做全媒体扫描。
