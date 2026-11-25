# 轨迹 Action / State 关节检测（Legacy / Frozen）

> **只读历史审计**：记录 2026-11-19 候选索引排查，非新版发布证明；新版 `v2_eef8` 见 [releases.yaml](../releases.yaml)，逐源计数见 [joint-check-progress.md](joint-check-progress.md)。

- **脚本**：`scripts/data/trajectory/check_joints.py`、`scripts/data/trajectory/reindex_joint_checks.py`。

## Bucket 历史发布路径

- **组合与专项索引**：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/joint_checked_20261119T1748/`
  - `pretrain18/`：18 源组合（不含 `agilex` 与 RoboTwin2），共 333,130 条轨迹，剔除 76,344 个窗口、保留 1,142,217,826 个窗口。
  - `posttrain/robotwin2_clean_2500/indexes/`：Clean2500 五任务索引（保留全部 2,586,435 个窗口；首帧 action NaN 为不读取的占位，未剔除）。
  - `pretrain/abc130k/abc-tasks.sqlite`：ABC 单源无异常索引。
- **18 份完整单源索引**：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/joint_single_20261119T1803/indexes/<数据集>/tasks.sqlite`

## 核心结论与约束

- **不可混用**：`horizon_shanghai_highcam` / `lowcam` 在 18 源组合中已跨源去重（3,051 / 1,487 条），完整单源索引为 27,018 / 11,431 条；组合用 `pretrain18/`，单源用 `joint_single_20261119T1803/`。
- **单源验证与统计未对齐**：单源索引不含留出划分，且完整 `lowcam` / `highcam` 各含 5 条原组合验证轨迹别名，单源训练前须重新对齐验证集与 XYZ 统计。
- **已知异常**：
  - `horizon_giga_piper_x`：7 条轨迹、14,727 步第 14 维夹爪超阈值（原值 -0.584 至 -0.350），剔除 73,884 个窗口（经验阈值，待复核）。
  - `challenge` / `horizon_agilex_piper` / `horizon_shanghai`：分别检出 20 / 22 / 2 个极端异常步，剔除 1,188 / 1,134 / 138 个窗口。
  - `agilex` 因既有问题排除；`agibot`、`horizon_grasp_anything`、`interna1_arx_lift2` 因 Catalog 不完整未扫；LIBERO / RoboCasa / BEHAVIOR 暂不支持。

## 检测规则与命令

检测 train split 原始关节与夹爪的非有限值，及按 joint 归一化后绝对值 `> 10` 的候选异常（经验排查阈值）；有 action 异常剔除对应窗口，state 异常保守剔除锚点窗口。

```bash
python -m scripts.data.trajectory.check_joints \
  --task-config data/trajectory/tasks/robotwin.yaml --source <数据集> \
  --index-root <原任务索引目录> --work-dir <JFS工作目录> --output-dir <JFS新索引目录> \
  --ranks 32 --io-threads 16 --normalized-limit 10
```