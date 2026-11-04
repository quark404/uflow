# 图文LMDB工具

本模块负责自有JFS图文数据的转换、整理和bucket发布。**接入验收与存储规则只维护在[数据README](../README.md)，数量与进度只维护在[状态页](../DATA_PROCESSING_STATUS.md)和[来源登记](../dataset_info.json)。**

## 处理链路

| 输入 | 入口 | 输出与边界 |
|---|---|---|
| 自下载VQA/caption原包 | `plan.py`、`readers.py`、`convert.py` | 固定清单→实体分片；保留完整文本、图片和train/review |
| 原始SAT、InfoVQA分片 | `repack.py`、`normalization.py` | 归并重复、规范SAT选项、保留答案别名；InfoVQA冲突问答另存review |
| 真正的 `Cambrian10M.jsonl` | `cambrian10m.py` | 统一逻辑数据集、64个内容哈希分片槽；caption、review、无图对话隔离 |
| Cambrian10M COCO QA＋官方图像划分 | `coco_qa_train.py` | 只用train2014图像，排除val2014/val2017及已知probe，另建去重后的单图QA训练分区 |
| 已完成的实体LMDB | `media_groups.py`、`transfer.py` | 单图/所有多图/视频分组→JFS读回→SHA256校验→自有bucket发布 |
| 已排队且目标仍为空的集合 | `parallel_transfer.py` | 保留活跃复制器，预约未写数据的成员目录后交给独立进程；不复用中断文件、不改冻结源清单 |
| 已发布分片 | `audit.py`、`collection_inventory.py` | 只读抽样、结构/文本规则与库存统计，不等于图片解码或训练验收 |

旧Cambrian7M子集不作为新版输入，也不与新版重复选用。原Cambrian整理包同图固定落入同一内容哈希片并做跨来源精确去重；COCO补充完成同图QA去重，但与原train的QA重叠仍待核对。统一collection不等于跨两批去重；来源名仅作元数据，不给子来源或分片独立训练权重，也不合成巨型LMDB。

## 格式与分组

每个物理分片为 `index/meta/labels/image` 四库及 `COMPLETED.json`。逻辑分片清单只记录子片路径、计数和标记哈希，不另存一份图像库。

自有bucket目录统一为 `<dataset>/{images_01,images_02,video}/<kind>/.../<split>/`：
- 单图进入 `images_01`，所有>=2张的多图进入同一个 `images_02`；视频按时序标记进入 `video`。
- 原始图片顺序、完整问答/caption及来源保留；不取首图、拼图或改任务类型。
- 混存分片只按上述类别重分组，不按三图、四图等具体数量再拆。
- 目录清单中的物理分片引用用于读取和溯源，不是独立的训练来源权重。

训练侧复用 `juice/data/adapters/lmdb_vqa.py` 与 `ImageReader`；读取只读、无锁、不创建源文件。单图混训仍只接受显式选中的train VQA，英文、unknown token及长度检查留在每次训练启动时。

## 命令

**先查现存进程和完成标记，不重复启动当前转换或迁移。** 以下仅查看参数，不执行数据操作：

```bash
python -m data.image_text_lmdb.repack --help
python -m data.image_text_lmdb.cambrian10m --help
python -m data.image_text_lmdb.coco_qa_train --help
python -m data.image_text_lmdb.transfer --help
```

`repack --verify-only`核对完整实体包的索引、QA、元数据与数量，并抽查图像哈希/解码。`audit`只检查抽样结构和文本，不解码图片；二者都不替代正式混合加载与GPU短训。

`transfer --plan <冻结清单> --workers 2 --bandwidth-kib 65536`按计划复制，单worker限速64 MiB/s。目标数据集目录必须全新；先校验四个数据文件，再发布原始分片标记和整套 `TRANSFER_COMPLETED.json`。不修改或删除已有bucket对象，不自动修复中断目录，不生成持久训练筛选索引。

已有Cambrian补充分区不重跑上述整套CLI。增量流程复用 `transfer_one` 校验并复制到全新子目录，仅发布该增量的完成标记；两批成员均完成后再新增统一train collection。当前脚本与回执由 `processing_info.json → coco_qa_train_v1` 指向，不修改正在运行的原迁移或原bucket清单。

## 写入实现

随机写密集的转换元数据使用独立本地scratch，关闭写入后复制到JFS；图片批量提交，发布标记前强制同步。最终LMDB与报告保存在自有JFS，scratch不是训练索引。容量分片与分组不改变原始监督语义，当前GPU训练是否选用另查[训练台账](../TRAINING_DATASETS.md)。
