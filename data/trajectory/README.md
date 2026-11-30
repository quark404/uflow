# 轨迹数据导航

本目录维护当前活跃的 **`v2_eef8` 单主视角（`top`）** 资产、物理契约与发布台账。

| 入口 | 用途 |
| :--- | :--- |
| [releases.yaml](releases.yaml) | 唯一正式发布台账，记录每个已验收源的版本、条数与状态。 |
| [adaptation/README.md](adaptation/README.md) | 全部 12 个机器人家族的物理语义、动作/状态对齐与特殊约束总表。 |
| [sources/pretrain_policy.yaml](sources/pretrain_policy.yaml) | 预训练选源策略（当前启用全单主视角 `single_top`，纳入单视角 `robotwin2_clean_2500`，排除 `robotwin2_0` 系列）。 |
| [sources/](sources/) & [tasks/](tasks/) | 源媒体/Catalog 配置与相机/窗口任务规则。 |
| [数据接入与发布手册](../../docs/data-onboarding.md) | 清洗、发布、验收、建索引与编锁标准流程。 |
| [robotwin.md](robotwin.md) | **Legacy / Frozen**：旧版 19 源 Pretrain / 5 本体 Posttrain 配方参考。 |
| [VQA 注册表](../vqa/datasets.json) | 图文数据独立注册表，与轨迹索引解耦。 |

## 当前数据总账（`v2_eef8` 单主视角）

- **已验收登记**：45 个单主视角源 / **1,003,331 条**轨迹（含 `agibot`、`abc130k`、单视角 `robotwin2_clean_2500`、`robocasa_pretrain_mg`、RoboMind2 r8 四本体等）。
- **标准预训全量配方**：40 个单主视角源（排除 `robotwin2_0` 系列），跨源去重后 **914,323 条**（`train 901,256` / `val 13,067`）。

## 登记与统计口径

- **严格分层**：`published`（通过 `PUBLISH` + `CHECK_SOURCES`）→ `verified`（通过 `LOADER_PREFLIGHT`）→ `locked`（编入 `recipe.lock.yaml`）。登记入台账不会自动改变任何训练配方。
- **表示与归一化**：`EEF8` 单臂为 `[xyz, qwxyz, gripper]`（双臂 16D）；`norm_stats.json` 仅在 QA 后的 `train` 干净帧拟合 `p1/p99`，四元数磁盘存储为 `qw >= 0`，训练构造窗口时按锚点自动做符号连续化。
- **计数口径**：`episodes` 按完整轨迹计数；`bad_frames.unique_frames` 为动作/状态/整帧异常去重后的唯一帧数。