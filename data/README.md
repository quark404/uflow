# 数据接入

`data/` 只存登记、配置和说明，不存 Python 实现、媒体或训练产物。
VQA 与 caption 统一归入 `vqa/`，但保留独立监督类型；轨迹归入 `trajectory/`。

| 内容 | 入口 |
|---|---|
| VQA / caption 来源、规模和选源 | [vqa/README.md](vqa/README.md) |
| 图文与 RoboTwin pretrain 逐源训练就绪情况 | [readiness.md](readiness.md) |
| 按数据集查看图文来源及适配器 | [vqa/sources/](vqa/sources/README.md) |
| 来源路径、单图/多图/视频、train/review 分区 | `vqa/datasets.json` |
| 下载、转换和发布收据 | `vqa/processing.json` |
| JUICE 参考数据与缺口 | [vqa/pretrain.md](vqa/pretrain.md) |
| 视频描述准备情况 | [vqa/video.md](vqa/video.md) |
| 轨迹来源与任务契约 | [trajectory/README.md](trajectory/README.md) |
| 各类轨迹表示、归一化和接入验收 | [trajectory/adaptation/README.md](trajectory/adaptation/README.md) |
| RoboTwin 六类训练接口、动作/state、归一化 | [trajectory/robotwin.md](trajectory/robotwin.md) |
| 轨迹库存、来源与任务配置 | `trajectory/inventory.json`、`trajectory/sources/`、`trajectory/tasks/` |

新增数据的登记、转换、验收及发布规范统一见
[数据接入规范](../.agent/instructions/data.md)。

## 配置只保留权威入口

- VQA：`vqa/configs/load.yaml` 是单图加载检查；正式训练配比在各平台配置中。
- 轨迹：`trajectory/sources/` 选媒体/catalog，`trajectory/tasks/` 选任务，两者与动作表示解耦。
  RoboTwin使用 `sources/robotwin.yaml` 和 `tasks/robotwin.yaml`，不为六种表示复制六套文件。
- 小样本通过CLI参数选择；可执行单轨迹示例在 `../examples/abc130k.yaml`，回归fixture在 `tests/fixtures/data/`。
  每次运行生成的 `episodes/tasks/train.yaml` 只写运行输出，不回写 `data/`。
