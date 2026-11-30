# 轨迹数据发布契约

本文规定轨迹数据发布的统一格式、统计口径与防泄漏底线。具体执行命令见 [data-onboarding.md](data-onboarding.md)。

## 1. 两种发布形态

- **逻辑发布（`logical_episode_split`，当前主力）**：只读引用历史媒体（JPEG/PNG），不复制全量图像，仅落盘清洗后的 Catalog、统计与收据。
- **物理新建（`physical_pack_split`，仅全新原始数据）**：原分辨率无损 PNG 按相机分键存储，禁止有损转码或离线拼图；须通过 `splits.json` 显式拆分 `train` / `val` 物理 pack，通过 `policy.json` 声明通道语义与物理限位（禁止用数据极值冒充）。

## 2. 物理表示与统计口径

- **动作与状态（`EEF8`）**：单臂 8D `[xyz, qwxyz, gripper]`，双臂 16D；单主视角配方强制要求相机布局为 `single_top`（仅 `top`）。
- **四元数**：磁盘存储统一为 `qw >= 0`；训练构造窗口时由 Loader 按锚点自动做符号连续化，不改写原始发布数据。
- **归一化（`norm_stats.json`）**：仅在 QA 后的 `train` 干净帧拟合 `p1/p99`，四元数不缩放、不裁剪；`EEF8` 与关节统计严禁混用。

## 3. 发布门禁

- **100% 媒体校验**：`PUBLISH` 必须完成全量帧键回读无缺失后，才允许原子写入 `PUBLISHED.json`；未见 `PUBLISHED.json` 禁止建索引或加载。
- **零泄漏**：已拟合 `norm_stats.json` 的 `train` split 严禁再抽 holdout；`train` 与 `val` 按 `(pack, uuid)` 严禁交叉。