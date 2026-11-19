# RoboCasa

代码：`juice/dataloader/trajectory/robocasa/<来源ID>.py`。

| 来源ID | 记录筛选 | joint | EEF7 / EEF8 / Norm |
|---|---|---|---|
| robocasa_pretrain | stationary，非MimicGen | 不推断IK标签 | OSC→TCP审计；正式norm TODO |
| robocasa_pretrain_mg | stationary，MimicGen | 同上 | 同上 |
| robocasa_target | stationary，非MimicGen | 同上 | 同上 |

Native OSC7有action接口。固定转换只有在base_motion=0、control_mode=-1且
显式 `verified_stationary_osc_local_005_05` 时才使用p+0.05u、R·Exp(0.5u)。
command[t]目标落destination[t+1]，不是把observed state当执行后到达值。
Observed state需真实xyz/qwxyz和两个指位；指位差/0.08，不借command夹爪替代。
底盘/其他模式不偷偷过滤后冒称全量；当前source筛选保持既有stationary策略。
无可直接套用的joint统计，EEF XYZ/姿态/控制尺度归一化TODO。
必验：上述控制模式、state、MimicGen筛选、时间对齐和主相机，再走 [总流程](../../README.md)。

当前验收：3源各1条bucket原生action/图像加载通过；EEF转换有离线契约回归，
实际控制模式/独立state和正式norm仍待继续验收。
