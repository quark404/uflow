# LIBERO

代码：`juice/dataloader/trajectory/libero/<来源ID>.py`。

| 来源ID | joint | EEF7 / EEF8 | Norm |
|---|---|---|---|
| libero_spatial | 不推断IK标签 | 单臂控制→绝对TCP审计 | 正式EEF训练norm TODO |
| libero_object | 同上 | 同上 | 同上 |
| libero_goal | 同上 | 同上 | 同上 |
| libero_10 | 同上 | 同上 | 同上 |

原生action7为控制命令，不是假joint。EEF转换需显式 `verified_absolute_xyz_rotvec` 依据。
command[t]对齐destination[t+1]，首目标无效；state不平移时间。
Observed EEF需pose+两个真实指位及 `verified_hwm_libero_rotvec_tcp_width008` 契约；
沿用HWM TCP旋转修正、指位差/0.08，不能拿command gripper伪造state。
没有可直接复用的HWM joint表，不猜XYZ范围、rotvec/π或逆FK关节。
必验：包控制模式、官方suite划分、TCP修正、指位、时间对齐，再走 [总流程](../../README.md)。
已有转换审计不等于正式训练/benchmark执行已打通。

当前验收：4源各1条bucket原生action/图像加载通过；EEF转换有离线契约回归，
真实控制来源/完整observed EEF及正式norm需继续验收。
