# 轨迹物理 LMDB 发布规范

完整接入命令见 [docs/data-onboarding.md](data-onboarding.md)。本文仅规定新建物理 LMDB（`physical_pack_split`）的输入契约与发布门禁。

## 转换输入契约

- **`splits.json`**：按 episode ID 显式声明 `train` / `holdout` / `val` / `test`；`holdout` 落入物理 `val` pack，严禁与训练帧混 pack。
- **`policy.json`**：分别声明 `action` 与 `state` 的 `fields`、`semantics`、通道分组（`joint`、`xyz`、`quaternion`、`rotation_6d`、`unit_gripper`、`encoder_gripper`）、物理 `bounds` 及 `[warn, fail]` 步差阈值（单位：弧度/米）。限位须由源维护方确认，不得用语料极值冒充。
- **Clean2500 口径**：原生 14D 双臂关节（每臂 6 关节 + 1 单位夹爪）；`action` 为 `lerobot_action_from_previous_observation`，`state` 为 `observed_joint_position`，不可互代。

## 存储、质检与归一化规则

- **无损独立视角**：原分辨率无损 PNG，按 `head_camera` / `left_camera` / `right_camera` 分键存储，禁止有损转码、缩边或离线拼图；训练读取后再走共享 Mosaic。
- **QA 与统计**：转换校验 PTS、帧数与标签对齐，输出 `qa_report.json`（分位数离群仅告警不自动删帧）。`norm_stats.json` 仅拟合合格训练集（默认 `p1/p99`，可通过 `--normalization-percentile 0.5` 切 `p0.5/p99.5`），旋转不缩放、不裁剪。

## 发布与交付门禁

- 经授权后由 `publish_robotwin_clean` 发布至全新 Bucket 版本目录，复验视角键、PTS 与统计量，最后原子写入 `PUBLISHED.json`；未完成版本禁止建索引或加载。
- 物理验证 split 下 `validation_episodes` 留空，禁止在已拟合的 `train` pack 重划 holdout；切换 EEF 表示须使用匹配的 EEF 统计，不得套用关节统计。
- 动作模型以原生 `.pt` 交付；仅做 VQA 时用 `export --vqa-only`（无动作推理契约）。