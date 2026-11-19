# ABC130K

代码：`juice/dataloader/trajectory/abc130k/`。train106,165、官方val1,359条。

| 来源ID | joint | EEF7 | EEF8 | Norm |
|---|---|---|---|---|
| abc130k | 双臂14 | 双臂14，FK接口 | 双臂16，FK接口 | 本源HWM joint affine；EEF XYZ统计TODO |

- joint与夹爪取 `config_abc130k_dataset.py` 固定scale/shift。
- ABC目标夹爪使用master；state使用observed，不能复制action。
- EEF8默认XYZ米、qwxyz不缩放、夹爪沿用ABC参数；EEF7旧rotvec/π仅实验，norm TODO。
- 旧 `abc130k_lmdb`、英文子任务标注、七任务和bucket任务缓存继续可用；
  新FK视图用 `hwm_representation_lmdb`，不套ABC专用缓存。
- 必验：双臂顺序、master/observed差别、英文区间、官方val隔离、原生与FK窗口对齐。
  标准流程见 [总表](../../README.md)。

当前验收：本源1条bucket实样的三表示、独立state、归一化反向和五任务通过；非全量媒体验收。
