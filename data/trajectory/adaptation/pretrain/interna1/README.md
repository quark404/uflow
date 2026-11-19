# InternData

代码：`juice/dataloader/trajectory/interna1/<来源ID>.py`。

| 来源ID | joint | EEF7 | EEF8 | Norm/库存 |
|---|---:|---:|---:|---|
| interna1_agile_split_aloha | 双臂14 | 14 | 16 | 本源HWM；66,096条，完整索引 |
| interna1_arx_lift2 | 双臂14 | 14 | 16 | 本源HWM；157,710条部分库存，6包失败 |

按固定HWM源定义计算FK，不因名称含Lift2自行增加/丢弃未登记维度。
Action夹爪master-if-available，state独立observed；tensor序列解包复用共享LMDB。
EEF8默认XYZ米、qwxyz原样、夹爪本源affine；各源XYZ统计和全部EEF7 norm TODO。
Lift2有读取/三表示接口，但失败包未修，不能用部分catalog直接宣称全量可训。
必验：原始tensor/分片形状、master存在/缺失、lift本体契约、失败包和主视角。
按 [总流程](../../README.md) 验收。

当前验收：Split ALOHA的1条实样三表示/五任务通过；Lift2离线接口通过，
完整catalog验收因旧失败包被拒绝，没有绕过。
