# 轨迹家族物理契约总表

本页汇总各机器人数据源的原生维度、动作/状态对齐语义、FK/TCP 约束与已知限制。
具体已发布的 Bucket 路径、版本号、条数与状态一律以 [releases.yaml](../releases.yaml) 为准（接入流程见 [docs/data-onboarding.md](../../../docs/data-onboarding.md)）。

## 通用口径

- **joint**：保留本源原始关节顺序与夹爪单位，旧路径使用 `juice/dataloader/trajectory/common/hwm_contracts.json` 中逐源固定 `joint_min_max` 做 `z = (raw - shift) / scale`（不裁剪）。
- **EEF8（主力）**：单臂 8D `[x, y, z, qw, qx, qy, qz, gripper]`、双臂 16D；新版 `v2_eef8` 逻辑发布使用源自带 train-only QA 后 `p1/p99`（`norm_stats.json`），四元数磁盘存储 `qw >= 0` 不缩放，训练构造窗口时按锚点自动做符号连续化。
- **EEF7**：单臂 7D / 双臂 14D（`rotvec`）；全部正式归一化统计为 TODO（旧 `rotvec / π` 仅作历史实验）。
- **Action / State**：`action` 取未来目标，`state` 独立取 anchor `t` 观测；**严禁**假设 `state[t] = action[t-1]` 或用验证集拟合统计。

---

## 1. 全量家族契约一览（对应 `juice/dataloader/trajectory/<代码目录>/`）

| 家族（源数） | 代码目录 | 原生 Joint / 控制 | EEF8 宽度 | 动作与状态物理契约 / 关键约束 |
| :--- | :--- | :--- | :--- | :--- |
| **ABC130K** (1) | `abc130k/` | 双臂 14D | 16D | `action` 为 `absolute_observed_joint_target_with_master_gripper`（夹爪取 **master**）；`state` 始终取 **observed**。严格保留官方 1,359 条 `val` 隔离（主版 `v2_eef8_20261129_master_gripper`：`106,165 / 1,359`）。 |
| **Horizon / Piper** (17) | `horizon_manipulation/` | 双臂 14D | 16D | 17 源各自独立 HWM 合同（同地区 Piper 旧版与 Piper-X 的 URDF/TCP 独立）。Action 夹爪有 master 取 master 否则 observed；state 始终 observed。`horizon_grasp_anything` 为 `horizon_beijing` 别名需按包 UUID 去重；`challenge` / `challenge_finetune` 含自有英文任务映射。原始 `agilex` 曾检出极值异常（旧 18 源配方曾排除），入训须走新版 QA 清洗版。 |
| **RoboMind2 r8** (4) | `robomind2/` | Franka `2×8`<br>UR `2×7` | 16D | Pinned r8 manifest 指定 profile 与 split；UR 序列按 `source_uuid` 成组不跨 train/val 拆分，序列间不跨段构窗。`franka_set1`/`set2` 主视角 `front`，`ur01`/`ur03` 主视角 `top`；双臂左前右后，各 profile URDF/TCP 独立绑定 `hwm_contracts.json`。Destination 行 `i` 的 target = puppet 臂 + master 夹爪，observed state = puppet 臂 + puppet 夹爪；夹爪闭合转开度 `1 - u`（不裁剪）；Row 0 无标签不入 fit，动作窗从 `anchor + 1` 开始。 |
| **RoboTwin2 Clean 2500** (1) | `robotwin/` | 双臂 14D | 16D | 源自 HWM LeRobot Clean 子集（50 任务 50 分片，原 2,500 条，QA 后 `2,393 / 100`）；`pretrain_policy.yaml` 中替代 `robotwin2_0` 系列。原 14D 为左 6+1 + 右 6+1；UFlow 按目标帧索引 `target[t+1] = source_action[t]`，目标帧 0 无前驱屏蔽；每条固定用首条英文描述。主力单视角版 `v2_eef8_20261129_single_top`（另有三视角对照 `v2_eef8_20261124`）。 |
| **RoboTwin2 & RoboTwin1** (6) | `robotwin/` | 双臂 14D<br>(双 Panda 16D) | 16D | `robotwin1_0` 为 ALOHA v1；`robotwin2_0` 含 ALOHA v2（夹爪 `(g-0.5)/0.5`）、Piper、UR5+WSG、ARX-X5A、双 Panda（7 关节不截断）。`robotwin2_0` 系列当前不入预训策略；历史配方见 [robotwin.md](../robotwin.md)。 |
| **AgiBot** (1) | `agibot/` | 原生 20D | 16D | 原生 20D 含双臂/夹爪/head/body；全身 FK 输入 18D（保留躯干 pitch 与米制 lift 计算共享 `base_link` 下双臂 TCP），仅 EEF8 输出丢弃 head2/pitch/lift（记于 `dropped_body_dims`）；不支持 EEF7。夹爪用 HWM 负斜率标定 `0 闭 / 1 开` 不裁剪；主视角 `top → head`；旧库存须排除失败分片 `707_shard_000`。 |
| **Table30** (4) | `table30/` | 双臂 14D (`aloha`, `dos_w1`)<br>单臂 7D (`ur5`, `arx5`) | 16D / 8D | 4 源独立 HWM 表，不共用统计参数；保留各自原生关节与夹爪单位。 |
| **InternData** (2) | `interna1/` | 双臂 14D | 16D | `interna1_agile_split_aloha`（完整可用）；`interna1_arx_lift2` 旧 Catalog 含 6 失败包，未通过全量验收。Action 夹爪 master-if-available，state 独立 observed；按固定 HWM 定义算 FK，不自行增删维度。 |
| **DROID** (1) | `droid/` | 单臂 8D (Panda 7+1) | 8D | 主视角为外部 `ext1`；observed state 拼接 `joint_positions` + 独立 `gripper_position`。`skip_action` 仅屏蔽对应目标帧，不压缩时间轴（该帧 observed state 仍有效）。 |
| **RH20T** (7) | `rh20t/` | 单臂 8D (`flexiv`/`franka`/`kuka`)<br>单臂 7D (`ur5`) | 8D | 全部单臂（末维夹爪），7 源各自独立 URDF 与 HWM 表。主视角按 meta 排除 `wrist_cam`；逐帧 `time_shift` 仅绝对偏差 `< 200ms` 时有效。 |
| **RoboCasa** (3) | `robocasa/` | 原生 OSC7 控制命令 | 8D | 含 `pretrain` / `pretrain_mg` / `target`，仅筛选 stationary（不猜 IK joint）。仅 `base_motion=0`、`control_mode=-1` 且显式 `verified_stationary_osc_local_005_05` 时用 `p+0.05u, R·Exp(0.5u)` 转 TCP；`command[t]` 对齐 `destination[t+1]`；observed state 需真实 `xyz/qwxyz` + 两指位（`diff/0.08`，不借 command 夹爪）。 |
| **LIBERO** (4) | `libero/` | 原生 action7 控制命令 | 8D (审计) | `spatial` / `object` / `goal` / `10`；原生控制命令不猜 IK joint。`command[t]` 对齐 `destination[t+1]`（首目标无效）；observed EEF 需 pose + 两真实指位（`diff/0.08`）及 `verified_hwm_libero_rotvec_tcp_width008` 契约，不拿 command gripper 伪造 state。 |
| **BEHAVIOR1K** (2) | `behavior/` | 原生 joint20 + mobile3 (23D) | — | `manipulation` / `navigation`；joint20 含 torso4 + 双臂/夹爪16，mobile3 单独保留不送手臂 FK。无 23D 归一化表且旧 Catalog 各有 50 失败包，**未开放训练**。 |
| **RoboDojo** (1) | `robodojo/` | ARX X5 双臂 14D `abs_qpos` | — | 源为 LeRobot v2.1（3,500 条 / 35 任务，与 `language_v1/v2` 共用视频不可重复入训）；仿真/真机身份待确认，暂归 `unclassified`。尚未完成归一化、关节检测与 Bucket 发布，**不可用于正式训练**。 |

---

## 2. 历史留档说明

- **`joint-check-progress.md`（Legacy / Frozen）**：2026-11-19 旧版关节排查扫描进度（保留作 `scripts/data/trajectory/check_joints.py --progress-file` 默认路径兼容，新版 `v2_eef8` 清洗不写入）。