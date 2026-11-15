# 数据接入

`data/` 只存登记、配置和说明，不存 Python 实现、媒体或训练产物。
VQA 与 caption 统一归入 `vqa/`，但保留独立监督类型；轨迹归入 `trajectory/`。

| 内容 | 入口 |
|---|---|
| VQA / caption 来源、规模和选源 | [vqa/README.md](vqa/README.md) |
| 来源路径、单图/多图/视频、train/review 分区 | `vqa/datasets.json` |
| 下载、转换和发布收据 | `vqa/processing.json` |
| JUICE 参考数据与缺口 | [vqa/pretrain.md](vqa/pretrain.md) |
| 视频描述准备情况 | [vqa/video.md](vqa/video.md) |
| 轨迹来源与任务契约 | [trajectory/README.md](trajectory/README.md) |
| 各类轨迹表示、归一化和接入验收 | [trajectory/adaptation/README.md](trajectory/adaptation/README.md) |
| RoboTwin 六类训练接口、动作/state、归一化 | [trajectory/robotwin.md](trajectory/robotwin.md) |
| 轨迹库存、来源与任务配置 | `trajectory/inventory.json`、`trajectory/sources/`、`trajectory/tasks/` |

## 新数据必须完成的操作

1. **登记**：确认来源、许可、版本、英文标注、train/val/test 隔离及已有集合重叠。
2. **准备**：下载、转换先写自有 JFS 新目录；已有 bucket 对象只读适配，不复制或改写媒体。
3. **适配**：VQA/caption 在 `juice/dataloader/vqa/<dataset>/source.py` 声明 `SOURCE`；
   轨迹在 `juice/dataloader/trajectory/<类别>/<dataset>.py` 声明 `SOURCE`，并加入对应注册表。
   来源文件管身份/字段/策略，共享后端管读取/FK/任务；路径只登记在JSON/来源配置，不复制媒体。
4. **验证**：先跑相关离线回归，再验证全部选中来源可加载；按需要短训，
   检查实际接受量、有限 loss、固定验证隔离。抽样可读不等于全量验收。
5. **发布**：获准后仅写自有 bucket 新版本；回读校验完成标记和哈希，再更新登记。
   不覆盖、删除、改名或移动已有对象。
6. **选入训练**：显式更新配方来源和比例；“已下载”“已转换”“库存存在”不等于参与训练。

## 配置只保留权威入口

- VQA：`vqa/configs/load.yaml` 是单图加载检查；正式训练配比在各平台配置中。
- 轨迹：`trajectory/sources/` 选媒体/catalog，`trajectory/tasks/` 选任务，两者与动作表示解耦。
  RoboTwin使用 `sources/robotwin.yaml` 和 `tasks/robotwin.yaml`，不为六种表示复制六套文件。
- 小样本通过CLI参数选择；可执行单轨迹示例在 `examples/abc130k.yaml`，回归fixture在 `tests/fixtures/data/`。
  每次运行生成的 `episodes/tasks/train.yaml` 只写运行输出，不回写 `data/`。

## 标准读取契约

- LMDB 使用 `index/meta/labels/image` 四库及匹配的 `COMPLETED.json`；
  一图一个 episode，同图多问均保留，图片只存一份。
- 分片集合仍是一个逻辑来源，不能按物理分片数增加采样权重。
- Caption 不拼 QA 提示；QA 保留问题、答案与监督边界。按实际 tokenizer 检查未知 token 和长度。
- 单图 `images_01`、多图 `images_02`（所有>=2张）、视频 `video` 分开登记；
  当前单图配方不得静默选入多图或视频。
- 轨迹先按 episode 隔离训练/验证，再构造任务窗口；不假定 `state[t]=action[t-1]`，
  不将缺失标签补零当真实监督，不用验证集拟合归一化。
- 原始条目、落盘 QA/描述、过滤后接受量、实际曝光次数分别统计。
  `train_dataset_samples=0` 表示全候选过滤，不保证一个 epoch 全部遍历。

## 工具与验收

下载、转换、审核和发布在 `scripts/data/vqa/`，JUICE 准备在其 `pretrain/`，
视频下载在 `video/`，可选 WDS 打包在 `packing/`；轨迹工具在 `scripts/data/trajectory/`。

```bash
make test-data
python -m scripts.data.vqa.check_loading --config data/vqa/configs/load.yaml
python -m scripts.data.vqa.check_dataset --datasets sat infovqa docmatix
python -m scripts.data.trajectory.check_sources --sources droid table30v2_ur5
```

以上加载检查默认有界。全量检查需先将配置的选样预算设为全量，再设置
`--images-per-dataset 0`；GPU 短训另走正式训练入口，结果写输出目录，不写仓库。
已有 tar 可通过 `train_manifests` 读取；不能与 `train_datasets` 同次混用。
只读 bucket 没有 tar 也能走 LMDB/原生适配器，不要求复制全库后重打包。
