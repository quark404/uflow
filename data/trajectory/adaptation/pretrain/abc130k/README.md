# ABC130K

代码：`juice/dataloader/trajectory/abc130k/`。正式保留 **107,524 条**轨迹（`train 106,165` / 官方 `val 1,359`），共 **927 个 pack / 302,500,990 个帧键**。

| 来源 ID | joint | EEF7 | EEF8（当前正式） | Norm |
|---|---|---|---|---|
| `abc130k` | 双臂 14D | 双臂 14D（实验） | 双臂 16D（FK 接口，`single_top`） | `v2_eef8` train-only `p1/p99`（四元数不缩放） |

## 物理语义与契约

- **动作与状态语义**：`action` 为 `absolute_observed_joint_target_with_master_gripper`（目标夹爪取 **master**）；`state` 始终取 **observed**，严禁复制 action 冒充 state。
- **EEF8 表示**：每臂 `[xyz, qwxyz, gripper]`（双臂 16D），XYZ 单位为米，磁盘四元数 `qw >= 0` 且不做 affine，训练构造窗口时按锚点自动做符号连续化。
- **官方划分**：严格保留官方 1,359 条 `val` 隔离，禁止从已拟合的 `train` split 重划 holdout。
- **历史兼容**：旧 `abc130k_lmdb`、英文子任务标注与原 joint affine 参数（`config_abc130k_dataset.py`）保留作只读参考，新 FK 逻辑发布不套用旧专用缓存。

## 正式发布与验收记录

- **正式 Bucket 版本**：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/trajectory_cleaned/abc130k/v2_eef8_20261129_master_gripper`
- **全量媒体与源级验收**：
  - `PUBLISH` 完成 927/927 pack、302,500,990 个帧键 100% 回读校验，通过 `CHECK_SOURCES`。
  - `LOADER_PREFLIGHT` 实测 5 条真实轨迹、3 个 batch、16 步窗口，无 `NaN/Inf`；动作 / 状态归一化往返最大误差 **`2.98e-8` / `1.86e-9`**；160 对相邻四元数最小点积 **`0.9999243`**。
  - 已登记至 [releases.yaml](../../../releases.yaml) 并纳入全量单主视角锁文件。