# 轨迹 Posttrain

| 数据集 | 类型 | 存储状态 |
|---|---|---|
| [RoboTwin2](robotwin2/README.md) | 仿真 | 已有 LMDB；Clean 2500 为独立来源 |
| [LIBERO](libero/README.md) | 仿真 | 已有原生 LMDB |
| [BEHAVIOR1K](behavior1k_lmdb_data/README.md) | 仿真 | 已有 manipulation / navigation LMDB |
| [RoboDojo](robodojo/README.md) | 待核实 | LeRobot 转 LMDB 已启动 |

已登记的其他来源无需重复转换；已有 LMDB 不代表通过训练验收。RoboDojo
仿真/真机身份确认前暂存 `unclassified`，不与已确认类型混放。分类不改变
训练选源；数据验收见[适配总表](../README.md)。
