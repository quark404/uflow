# RoboTwin2 Clean 2500

独立来源 `robotwin2_clean_2500`，源自 HWM 的 LeRobot Clean 子集：**原始 2,500 条轨迹、50 个任务、549,787 帧**。在预训练策略 [pretrain_policy.yaml](../../../sources/pretrain_policy.yaml) 中，已正式用于替代 `robotwin2_0` 系列（排除 20k+ 的 `robotwin2_0` 及其变体）。

## 数据结构与物理语义

- **存储与视角**：按任务分成 50 个物理分片（1 个逻辑来源），原分辨率无损 PNG（640×480）。
- **语言描述**：每条轨迹固定使用原始 episode 的第一条英文任务描述，不随帧切换（保留原始描述列表供审计）；全部 2,500 条首选描述已通过英文与 Flan-T5 128-token / 未知词检查。
- **原始编号与索引对齐**：转换保留 `source_episode_index` 映射；原始 14D 顺序为左臂 6 关节 + 左夹爪 + 右臂 6 关节 + 右夹爪，全量检查非末帧 `action[t] == state[t+1]` 不一致帧数为 `0`。
- **目标帧对齐**：UFlow 以目标帧索引（`target[t+1] = source_action[t]`），目标帧 0 无前驱并屏蔽（不参与统计拟合与训练 loss），末帧不虚构下一帧目标。`action` 与 `observation.state` 独立读取，不互相替代。

## 正式发布版本（当前主力：单主视角 `v2_eef8`）

| 项目 | 正式单主视角版（当前预训锁使用） | 历史三视角版（保留对照） |
|---|---|---|
| **版本号** | `v2_eef8_20261129_single_top` | `v2_eef8_20261124` |
| **相机布局** | `single_top`（仅 `top → head_camera`） | `t_mosaic_3view`（`head` + `left` + `right`） |
| **保留轨迹（train / val）** | **2,493**（`2,393 / 100`，QA 剔除 7 条） | **2,493**（`2,393 / 100`） |
| **归一化统计** | train-only QA 后 `p1/p99`（四元数不缩放） | train-only QA 后 `p1/p99` |

- **全量校验与实测（`v2_eef8_20261129_single_top`）**：
  - 复用原生单视角媒体 `robotwin2_clean_2500/v1_20261117T201054`，原 100 条 `val` 完整保留且与 `train` 零重叠；全量校验 50/50 pack、**548,266 个帧键**通过 `CHECK_SOURCES`。
  - `LOADER_PREFLIGHT` 实测 5 条真实轨迹、3 个 batch、16 步窗口，无 `NaN/Inf`；动作 / 状态归一化往返最大误差 **`1.49e-8` / `7.45e-9`**；相邻四元数最小点积 **`0.999267`**。
  - 已登记至 [releases.yaml](../../../releases.yaml) 并编入全量单主视角锁文件。

## 底层只读参考路径

- 原生单视角媒体：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/robotwin2_clean_2500/v1_20261117T201054`
- 历史单视角 Catalog：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/robotwin2_clean_2500/v1_20261117T201054`
- 选源配置：[robotwin2_clean_2500.yaml](../../../sources/robotwin2_clean_2500.yaml)