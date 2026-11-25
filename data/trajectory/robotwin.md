# RoboTwin（Legacy / Frozen 配方参考）

> **只读冻结资产**：本文仅记录旧版 RoboTwin 19 源 Pretrain / 5 本体 Posttrain 配方口径；新版 `v2_eef8` 清洗发布仅登记于 [releases.yaml](releases.yaml)。

- **旧 Pretrain**：19 个净贡献来源 / 348,323 条净 Catalog 轨迹（已排除 33,911 条别名重复），逐源 XYZ 统计见 [normalization/progress.yaml](normalization/progress.yaml)。
- **旧 Posttrain**：5 个本体 / 49,276 条轨迹（RoboTwin2 ALOHA v2 29,340、Piper 13,329、UR5+WSG 2,032、ARX-X5A 2,306、双 Panda 2,269）。
- **配方与任务文件**：选源见 `sources/robotwin.yaml`，五任务见 `tasks/robotwin.yaml`，逐源适配器见 `juice/dataloader/trajectory/<类别>/<来源ID>.py`。

## 动作与状态表示

| 表示 | 每臂字段 | 双臂原生维度 |
|---|---|---:|
| `joint` | 本源固定关节顺序 + 夹爪 | 14（双 Panda 为 16） |
| `EEF7` | `[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]` | 14 |
| `EEF8` | `[x, y, z, qw, qx, qy, qz, gripper]` | 16 |

- 原始关节经 `juice/dataloader/trajectory/common/hwm_contracts.json` 中的固定 URDF/FK 转为 source base 绝对 TCP。
- Action 为未来目标，State 为 anchor `t` 的 observed 关节（不回填未来动作）；`--state none` 时 `state_dim=0`。

## 旧版固定归一化（`hwm_affine`）

- 统一 `z = (raw - shift) / scale`，不裁剪、不用验证集拟合。
- **旧 Pretrain EEF8**：按「来源 × 本体 × 左右臂 × XYZ 轴」对训练集有效帧做 min/max 映射到 `[-1, 1]`；四元数不缩放（保持单位化且 `qw >= 0`）；夹爪沿用本源 HWM 表。总表位于 Bucket `juice_artifacts/xyz_minmax/robotwin_pretrain/v2_20261115/pretrain.yaml`（seed 4242 留出 100 条）。
- **旧 Posttrain ALOHA v2**：固定表位于 `normalization/robotwin2_0.yaml`（不可混用于 19 源 Pretrain）。

## 常用离线与启动入口

```bash
# 1. 离线拟合旧版 XYZ 统计
python -m scripts.data.trajectory.fit_robotwin_xyz --train-config <joint配方> --output <stats.json>

# 2. 离线构建/核验轨迹任务索引（加 --verify-only 仅校验）
torchrun --standalone --nproc-per-node=32 -m scripts.train.prepare_trajectory_cache \
  --config <recipe/train.yaml> --cache-dir <absolute-index-dir> \
  --set data_preparation_ranks=32 data_preparation_threads=16

# 3. 集群启动入口
python -m deployment.5090.submit.launcher robotwin --stage pretrain --action eef8 --state none --eef8-xyz-stats <stats.yaml>
# H20 入口：deployment/H20/submit/launcher.py
```