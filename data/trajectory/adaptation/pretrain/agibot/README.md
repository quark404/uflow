# AgiBot

代码：`juice/dataloader/trajectory/agibot/source.py`；当前112,846条部分库存，1包失败。

| 来源ID | joint | EEF7 / EEF8 | Norm |
|---|---|---|---|
| agibot | 原生20维，含双臂/夹爪/head/body | 全身训练schema TODO；仅TCP转换审计已有 | HWM原生20维affine；EEF/body表待确认 |

FK输入打包为18维，head2单独保留；训练joint20不按FK宽度截断。
state仍取同一时刻全部observed20维，不用未来目标替代。
双TCP不足以描述躯干/head，当前不开放纯EEF训练视图，不默默丢通道。
必验：20维顺序、head/body/lift单位、源HWM参数、语言时间范围、失败包。
先修完整catalog，再走 [总流程](../../README.md)，不要把部分库存当训练ready。

当前验收：原生joint20/独立state接口离线回归通过；完整catalog加载仍被旧失败包阻断。
