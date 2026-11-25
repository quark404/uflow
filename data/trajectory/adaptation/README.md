# 轨迹适配与验收

> **Legacy / Frozen**：[joint-check.md](joint-check.md) 与 [joint-check-progress.md](joint-check-progress.md) 仅用于追溯 2026-11-19 候选索引；新版 `v2_eef8` 清洗发布状态见 [releases.yaml](../releases.yaml)。

按用途分为 [pretrain](pretrain/README.md) 与 [posttrain](posttrain/README.md)（仅文档分类，不影响实际选源）。共登记 49 个机器人 action 来源（`EgoDex` 仅留档不入 `action_sources()`，`RoboDojo` 另计）。

| 类别 | 来源数 | 当前接口 | 逐源台账 |
|---|---:|---|---|
| ABC/YAM | 1 | joint / EEF7 / EEF8（保留旧 ABC reader） | [abc130k](pretrain/abc130k/README.md) |
| Horizon/Piper | 17 | joint / EEF7 / EEF8 | [horizon_manipulation](pretrain/horizon_manipulation/README.md) |
| RoboTwin | 7 | joint / EEF7 / EEF8 | [RoboTwin1](pretrain/robotwin1/README.md) / [RoboTwin2](posttrain/robotwin2/README.md) |
| Table30 | 4 | joint / EEF7 / EEF8 | [table30](pretrain/table30/README.md) |
| InternData | 2 | joint / EEF7 / EEF8（Lift2 库存不完整） | [interna1](pretrain/interna1/README.md) |
| DROID | 1 | 单臂 joint / EEF7 / EEF8 | [droid](pretrain/droid/README.md) |
| RH20T | 7 | 单臂 joint / EEF7 / EEF8 | [rh20t](pretrain/rh20t/README.md) |
| AgiBot | 1 | 原生 joint20（全身 EEF 待设计） | [agibot](pretrain/agibot/README.md) |
| BEHAVIOR | 2 | 原生 joint20 + mobile3（训练 norm 待补） | [behavior1k](posttrain/behavior1k_lmdb_data/README.md) |
| LIBERO | 4 | native 控制读取 / EEF 审计（不猜 joint） | [libero](posttrain/libero/README.md) |
| RoboCasa | 3 | native 控制读取 / EEF 审计（不猜 joint） | [robocasa](pretrain/robocasa/README.md) |
| RoboDojo | 1 | 原始 LMDB 已登记（训练表示待验收） | [robodojo](posttrain/robodojo/README.md) |

## 接口验收快照（2026-11-14）

- 37 个来源各 1 条 Bucket 实样通过三表示、独立 state、五任务加载及归一化反向检查；7 个控制源通过原生读取（正式 EEF norm 待批）。
- `Lift2`、`AgiBot`、`BEHAVIOR` 旧 Catalog 含失败包，非全量可训；基础环境缺 `pytorch3d`，未执行可选的 HWM 现场 FK 数值对照。
- 原始实样报告：`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/2026-11-14/dataset_categories_151522/`。

## 表示与归一化口径

- **joint**：按本源原始关节顺序与夹爪单位，用固定 HWM `joint_min_max` 做 `z = (raw - shift) / scale`（不裁剪）。
- **EEF8**：每臂 `[xyz, qwxyz, gripper]`；新版逻辑发布使用源自带 `norm_stats.json`（不叠加旧 XYZ），四元数不缩放。
- **EEF7**：全部正式 norm 仍为 TODO（旧 `rotvec / π` 仅作历史实验）。
- **Action / State**：action 取未来目标，state 独立取 anchor `t` 观测；验证集严禁参与统计拟合。接入流程见 [.agent/instructions/data.md](../../../.agent/instructions/data.md)。