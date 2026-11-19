# Table30

代码：`juice/dataloader/trajectory/table30/<来源ID>.py`。

| 来源ID | joint | EEF7 | EEF8 | Norm |
|---|---:|---:|---:|---|
| table30v2_aloha | 双臂14 | 14 | 16 | 本源HWM ALOHA表 |
| table30v2_ur5 | 单臂7 | 7 | 8 | 本源HWM UR5表 |
| table30v2_arx5 | 单臂7 | 7 | 8 | 本源HWM ARX5表 |
| table30v2_dos_w1 | 双臂14 | 14 | 16 | 本源HWM DOS-W1表 |

四源支持同表示独立state。共同公式是 `(raw-shift)/scale`，参数不是共用一张表。
EEF8默认XYZ米、qwxyz原样、夹爪本源affine；XYZ统计及全部EEF7 norm TODO。
必验：全局/高位主相机、单臂与双臂宽度、原始关节和夹爪单位、源base/TCP的真实安装标定。
库存完整不代表上述实体标定已通过；走 [总流程](../../README.md)。

当前验收：4源各1条bucket实样的三表示、独立state、归一化反向和五任务通过。
