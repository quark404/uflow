# BEHAVIOR1K

代码：`juice/dataloader/trajectory/behavior/<来源ID>.py`。
数据为 `/horizon-bucket/robot_lab2/datasets/all_data/behavior1k_lmdb_data/`，两个来源分别对应 manipulation 和 navigation。

| 来源ID | joint | EEF7 / EEF8 | Norm/库存 |
|---|---|---|---|
| behavior_manipulation | joint20+mobile3，原生23维 | 全身训练schema TODO；FK/TCP审计已有 | HWM仅有joint20表，mobile3归一化TODO |
| behavior_navigation | joint20+mobile3，原生23维 | 同上 | 同上；现有库存有失败包 |

joint20包含torso4和双臂/夹爪16；mobile轨迹3维另外保留，不当手臂关节送FK。
现有HWM表不能直接归一化23维，`native_normalization()`明确拒绝，不给底盘硬填1/π。
原生LMDB reader和完整FK/auxiliary审计保留；未批准全身表示/归一化前不开放训练视图。
必验：torso/mobile坐标和时间、navigation与manipulation来源区别、失败包、RGB相机。
按 [总流程](../../README.md) 完成schema和norm后再准入。

当前验收：两源旧catalog均有50个失败包；尚未通过完整来源加载或全身训练norm验收。
