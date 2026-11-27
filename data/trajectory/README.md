# 轨迹数据导航

| 分区 | 入口 | 用途 |
|---|---|---|
| **Active `v2_eef8`** | [发布台账](releases.yaml)、[数据接入流程](../../docs/data-onboarding.md) | 逐源登记新版清洗发布、冒烟和配方启用状态。 |
| **Active VQA** | [VQA 注册表](../vqa/datasets.json)、[逐来源说明](../vqa/pretrain/README.md) | 独立登记图文数据；VQA + ABC 混训不等于 RoboTwin 预训练选源。 |
| **Legacy / Frozen** | [HWM 库存](inventory.json)、[旧 XYZ 统计](normalization/progress.yaml)、[旧 18/19 源](#旧-1819-源) | 原始资产和旧配方的复现依据，只读保留，不追加新版清洗记录。 |
| **现有配置与适配** | [来源配置](sources/)、[任务规则](tasks/)、[逐类适配](adaptation/README.md) | 来源配置选媒体/Catalog，任务规则定义相机与窗口；原路径保留，发布台账不替代这些入口。 |

## 新版发布如何登记

- 每次发布按 `sources.<source_id>.<release>` 追加记录，以该版本的 `PUBLISHED.json` 和 `source.yaml` 为依据，不覆盖旧条目或复制媒体。
- `episodes` 按完整轨迹计数；`bad_frames.unique_frames` 是 action、state 和整帧标记去重后的帧数，不能把分项相加。`train_windows` 是特定任务规则的训练窗口数，不是轨迹数或实际训练曝光量。
- EEF8 每臂是 `[xyz,qwxyz,gripper]`。新版 `norm_stats.json` 对 train 的干净帧分别拟合 action / state 的 `p1/p99`，不叠加旧 `xyz_stats`。具体参数由发布源绑定。
- EEF8 发布数据仍采用 `qw >= 0`。构造训练窗口时，Loader 在归一化前按臂从锚点的观测四元数出发，对有效动作四元数选择连续符号；不改写发布数据、统计或掩码。
- `published`、`smoke_verified`、`enabled_in_recipe` 分别记录收据、冒烟和配方引用。发布或通过短训不会自动切换任何训练配方。

## 旧 18/19 源

以下只用于复现历史配方；`sources/robotwin.yaml` 是候选集合，不等于冻结选源。

| 版本 | 冻结入口 | 差异 |
|---|---|---|
| 19 源 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_catalog/merged_20261117T125000Z/catalog.sqlite`；[旧 XYZ 统计](normalization/progress.yaml) | 旧合并 Catalog，含原始 `agilex`；固定验证 100 条。 |
| 18 源 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/robotwin_pretrain/no_agilex_v1_20261118T2320/` | 去掉 `agilex`、保留独立源 `horizon_agilex_piper`，沿用旧 XYZ 子集；固定验证剩 92 条。保留 `robotwin1_0`，不含 RoboTwin2 五本体或 Clean2500。 |

旧入口与统计口径见 [RoboTwin 手册](robotwin.md)；候选过滤证据见 [旧关节审计](adaptation/joint-check.md)和[进度快照](adaptation/joint-check-progress.md)。这些快照不是新版清洗的收据。`sources/benchmark_recipes/` 中的 LIBERO / RoboTwin2 Piper 专项草案仍由单测引用，不作为已启用的训练配方。
