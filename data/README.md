# 数据导航

`data/` 只存登记、配置和说明，不存 Python 实现、媒体或训练产物。
VQA 与 caption 统一归入 `vqa/`，但保留独立监督类型；轨迹归入 `trajectory/`。

| 分区 | 权威入口 | 用途 |
|---|---|---|
| **Active `v2_eef8`** | [轨迹发布台账](trajectory/releases.yaml)、[轨迹导航](trajectory/README.md) | 新版轨迹发布只在这里逐源逐版本登记；发布、冒烟、入配方是独立状态。 |
| **Active VQA** | [注册表](vqa/datasets.json)、[逐来源说明](vqa/pretrain/README.md)、[图文总览](vqa/README.md) | 登记 VQA/caption 路径、模态和分区；训练选源与配比以实际配方为准。 |
| **Legacy / Frozen** | [历史轨迹库存](trajectory/inventory.json)、[旧 XYZ 统计](trajectory/normalization/progress.yaml)、[旧 18/19 源入口](trajectory/README.md#旧-1819-源)、[大规模配方版本](readiness.md) | 历史资产及 18/19 源配置只读留档，继续供原有工具与配方引用，不追加新清洗记录；配方版本表只记录选源历史。 |

登记、转换、验收和发布见[数据接入流程](../docs/data-onboarding.md)；Agent 操作规范见[数据接入 SOP](../.agent/instructions/data.md)。

## 配置与记录的边界

- [图文加载检查](vqa/configs/load.yaml)不是训练配方；[转换收据](vqa/processing.json)和[历史处理快照](vqa/progress.yaml)也不是注册表。
- 轨迹 `sources/` 选媒体和 Catalog，`tasks/` 定义任务和窗口；发布台账不参与运行时加载。每次运行生成的配置只写运行输出，不回写 `data/`。
