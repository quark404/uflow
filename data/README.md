# 数据导航

`data/` 仅存登记、配置与说明，不存代码、媒体或训练产物。VQA 与 Caption 归入 `vqa/`（保留独立监督），轨迹归入 `trajectory/`。

| 分区 | 权威入口 | 说明 |
|---|---|---|
| **Active `v2_eef8`** | [releases.yaml](trajectory/releases.yaml)、[trajectory/README.md](trajectory/README.md) | 新版轨迹逐源逐版本发布台账；发布、冒烟、入配方状态独立。 |
| **Active VQA** | [datasets.json](vqa/datasets.json)、[pretrain/README.md](vqa/pretrain/README.md)、[vqa/README.md](vqa/README.md) | 登记路径、模态与分区；实际选源与配比以训练配方为准。 |
| **Legacy / Frozen** | [inventory.json](trajectory/inventory.json)、[旧 XYZ 统计](trajectory/normalization/progress.yaml)、[旧 18/19 源](trajectory/README.md#旧-1819-源)、[readiness.md](readiness.md) | 只读留档，供旧工具与旧配方引用，不追加新清洗记录。 |

- 接入与发布流程见 [docs/data-onboarding.md](../docs/data-onboarding.md)，Agent 规范见 [.agent/instructions/data.md](../.agent/instructions/data.md)。
- `vqa/configs/load.yaml`、`vqa/processing.json`、`vqa/progress.yaml` 均为检查或历史快照，非注册表/训练配方；运行期生成的配置不回写 `data/`。