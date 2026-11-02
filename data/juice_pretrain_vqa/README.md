# 原包下载与历史Cambrian接口

本目录名保留兼容；当前项目是uflow。这里负责固定来源的原包下载和旧Cambrian7M处理，**不是完整Cambrian10M的新入口**。新增数据流程见[处理指南](../DATA_PREPARATION.md)，当前状态见[数据状态](../DATA_PROCESSING_STATUS.md)。

## 预训练原包下载

| 入口 | 职责 |
|---|---|
| `download_pretrain.py` | 固定BLIP3o Long/Short/JourneyDB与COCO原包下载 |
| `download_expansion.py` | 按冻结JSON白名单补充VQA/caption媒体；支持已校验文件复用与续传 |
| `download.py` | 旧Cambrian17源的下载与安全解压；部分通用下载工具仍被复用 |

固定revision、文件清单、下载收据、SHA及报告路径在[来源登记](../dataset_info.json)及JFS集合内维护。原包已下载的不重下，不全量解压再造图片副本；同目录有活跃进程时不重复启动或绕过锁。

BLIP3o/COCO原包下载完成不等于尚未转换。现有 `image_text_lmdb/convert.py` 已在处理分片；检查其真实进程和 `conversion_status.json`，不要按旧文档恢复第二套任务。

## Cambrian7M历史兼容

| 入口 | 保留原因 |
|---|---|
| `prepare_lmdb.py` | 旧 `Cambrian7M.jsonl` 的分类、去重、VQA写入与caption标注分离 |
| `prepare_captions.py` | 使用自有已下载图片补写旧caption LMDB，COCO保持review |
| `check_loading.py` | 共用的CPU图文/LMDB加载检查；bucket检查入口也调用它 |
| `load_ready.yaml` | 历史小范围读取配置，不是当前混训配方 |

旧版17个VQA来源已发布，属于历史子集；原图直读版、旧LMDB版与新的完整10M不能同时选用后直接相加。只有新的[图文模块](../image_text_lmdb/README.md)使用真正的 `Cambrian10M.jsonl`、全部所需媒体及内容哈希分片。

## Caption 补处理

Caption使用 `lmdb_caption`，与 `lmdb_vqa` 分别登记，保留完整描述和原有train/review边界。不能改个adapter标签就放进现有VQA＋轨迹配方；缺少自下载图片时记录缺失，不从bucket补一套媒体。

PixelProse详细描述位于JSON而非原始txt；COCO仅使用明确的训练图片。来源字段、split和任务语义由对应reader确认，不按数据集名字猜测。

## 检查与使用

在仓库根目录查看已有命令帮助，不会启动下载、转换或训练：

```bash
python -m data.juice_pretrain_vqa.download_expansion --help
python -m data.juice_pretrain_vqa.check_loading --help
```

加载检查只验证本次配置选中的样本及张量路由，不证明全媒体完整性、评测无重叠或正式模型GPU训练通过；报告只写JFS。新实体包验证及联合训练验收统一按[接入清单](../README.md#新数据集接入与验收)执行，不在本目录再维护一套重复标准。
