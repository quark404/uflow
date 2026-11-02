# 原包下载与兼容工具

目录名保留兼容，项目为uflow。新数据统一遵循[数据README](../README.md)；新版Cambrian和图文发布使用 [image_text_lmdb](../image_text_lmdb/README.md)，不从这里重新启动旧数据转换。

| 入口 | 职责 |
|---|---|
| `download_pretrain.py` | 固定BLIP3o Long/Short/JourneyDB与COCO原包下载 |
| `download_expansion.py` | 按冻结JSON白名单补充媒体，复用校验收据与续传 |
| `download.py` | 下载、安全解压与仍被当前链路复用的通用函数 |
| `prepare_lmdb.py` | 旧Cambrian分类/写库；部分函数仍被新版Cambrian复用，不能直接删除 |
| `prepare_captions.py` | 历史caption补处理，保留train/review边界 |
| `check_loading.py`、`load_ready.yaml` | CPU图文加载检查；默认检查bucket基线＋SAT/InfoVQA，不再默认选旧Cambrian |

数据路径在[来源登记](../dataset_info.json)，固定下载/转换记录在[处理入口](../processing_info.json)及JFS冻结清单中维护。原包不重下、不全量解压再造图片副本；同目录有活跃进程时不重复启动。

旧Cambrian子集仅保留历史读取兼容，不选入新训练。Caption使用 `lmdb_caption`，不能改标签加入VQA；缺少自下载图片时记录缺失，不复制bucket媒体补齐。

检查命令：`python -m data.juice_pretrain_vqa.check_loading --help`。它验证所选样本的图片、张量与QA边界，不代表全媒体完整性、评测隔离或正式GPU训练通过；报告只写JFS。
