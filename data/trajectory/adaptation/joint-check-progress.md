# 轨迹关节值检测进度（Legacy / Frozen）

> **只读历史快照**：2026-11-19 候选索引进度（路径与约束见 [joint-check.md](joint-check.md)）。此文件仍为 `check_joints.py --progress-file` 默认路径，新版清洗不写入。

## 2026-11-19 v2 索引汇总

| 配方 | 状态 | 候选异常步 | 剔除窗口 | 说明 |
|---|---:|---:|---:|---|
| RoboTwin pretrain（不含 `agilex`） | 18/18 源 | 14,771 | 76,344 | `challenge`(1,188)、`horizon_agilex_piper`(1,134)、`horizon_shanghai`(138)、`horizon_giga_piper_x`(73,884，待复核)，其余 14 源为 0 |
| Clean2500 五任务 | 1/1 源 | 2,500 | 0 | 首帧 action NaN 为不读取占位 |

## v1 原始单源扫描表（未跨源去重）

| 数据集 | 状态 | 已检轨迹 | 已检步数 | 异常步 | 剔除窗口 | 备注 |
|---|---|---:|---:|---:|---:|---|
| abc130k | indexed | 106,165 | 298,290,045 | 0 | 0 | - |
| agibot | failed | - | - | - | - | Catalog 不完整 |
| agilex | excluded | - | - | - | - | 关节/夹爪异常，暂停使用 |
| behavior_* (2) / libero_* (4) / robocasa_* (3) | unsupported | - | - | - | - | 暂不支持该检测 |
| challenge | indexed | 1,588 | 1,626,905 | 20 | 1,188 | - |
| challenge_finetune | indexed | 100 | 78,313 | 0 | 0 | - |
| challenge_self_collect | indexed | 149 | 104,591 | 0 | 0 | - |
| droid | scanned | 39,481 | 9,666,381 | 0 | - | - |
| horizon_agilex_piper | indexed | 33,099 | 38,804,622 | 22 | 1,134 | - |
| horizon_beijing | indexed | 65,605 | 24,778,241 | 0 | 0 | - |
| horizon_beijing_piper_x | indexed | 49,967 | 9,973,325 | 0 | 0 | - |
| horizon_giga_piper | indexed | 9,705 | 7,670,706 | 0 | 0 | - |
| horizon_giga_piper_x | indexed | 26,613 | 22,072,737 | 14,727 | 73,884 | 第 14 维夹爪漂移待复核 |
| horizon_grasp_anything | failed | - | - | - | - | Catalog 不完整 |
| horizon_pnp | indexed | 4,315 | 787,276 | 0 | 0 | - |
| horizon_shanghai | indexed | 9,944 | 3,929,128 | 2 | 138 | - |
| horizon_shanghai_fold_clothes | indexed | 23,967 | 15,462,612 | 0 | 0 | - |
| horizon_shanghai_highcam | indexed | 27,018 | 17,286,026 | 0 | 0 | 完整单源索引 |
| horizon_shanghai_lowcam | indexed | 11,431 | 4,584,816 | 2 | 138 | 完整单源索引 |
| horizon_shanghai_piper_x | indexed | 7,847 | 3,268,352 | 0 | 0 | - |
| horizon_wuwen_piper_x | indexed | 17,343 | 44,550,411 | 0 | 0 | - |
| interna1_agile_split_aloha | indexed | 66,096 | 46,535,455 | 0 | 0 | - |
| interna1_arx_lift2 | failed | - | - | - | - | Catalog 不完整 |
| rh20t_flexiv / flexiv_v2 | scanned | 2,844 / 1,493 | 1,487,901 / 707,945 | 16 / 8 | - | - |
| rh20t_franka / kuka / kuka_v2 / ur5 / ur5_v2 | scanned | 622 / 1,224 / 895 / 513 / 1,545 | - | 0 | - | - |
| robotwin1_0 | indexed | 1,700 | 545,543 | 0 | 0 | - |
| robotwin2_clean_2500 | indexed | 2,500 | 549,787 | 2,500 | 0 | 首帧占位 |
| table30v2_aloha | indexed | 10,554 | 10,154,810 | 0 | 0 | - |
| table30v2_arx5 / dos_w1 / ur5 | scanned | 6,250 / 12,043 / 3,073 | - | 0 | - | - |

未处理（沿用原索引）：`robotwin2_0`、`robotwin2_0_arx_x5a`、`robotwin2_0_franka_panda`、`robotwin2_0_piper`、`robotwin2_0_ur5_wsg`。