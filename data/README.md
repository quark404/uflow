# 数据导航

更新：**2026-11-02**。本目录只放来源登记、处理工具、任务规则和必要说明；原包、LMDB、缓存、日志和历史报告放JFS。**已有bucket只读，不复制、不改名、不覆盖；新增写入须另行确认目标与授权。**

## 当前重点

- **今日只整理SAT、InfoVQA和Cambrian10M**：按原始图片数写实体LMDB，单图先接入，多图独立保留；Cambrian是一个统一数据集，内部使用内容哈希分片，不按子来源分库，也不合成一个超大LMDB。正在执行的处理与最终目录见[图文模块](image_text_lmdb/README.md)。
- **原包转换**：其他图文数据继续使用已有转换进程，先查实际进程和JFS状态，不重复启动。下载、转换完成与参与训练是不同状态。
- **训练基线不变**：D04仍为基础四源VQA＋Robo2VLM＋ABC-130K。InfoVQA、SAT、Cambrian和caption不因适配完成自动进入训练。

## 新数据集接入与验收

**以后每加入一个数据集，都按下表走一遍。格式转换成功不等于能训练；只有完成真实混合加载和GPU短训，才算训练接入通过。**

| 步骤 | 做什么 | 通过标准 |
|---|---|---|
| 1. 确认来源 | 固定版本、许可、train/val/test；检查已有下载与重复数据 | 来源可追溯，不重下；评测数据不进入训练 |
| 2. 整理数据 | 自下载原包留在JFS；bucket已有数据只读适配 | 不改、不复制bucket，不把大文件存仓库 |
| 3. 统一格式 | 复用LMDB writer/reader；按原始图片数分区；VQA、caption、review分开 | 保留完整原图、问题、答案与来源；多图保序，不拼图冒充单图 |
| 4. 数据验收 | 全量核对索引、QA、元数据与数量；抽查图片哈希和解码；检查重复、评测重叠 | 计数一致，坏图/缺图/冲突有明确记录，验证报告通过 |
| 5. 联合加载 | 把新数据与旧VQA放入同一个真实 `VQAStream`，使用正式tokenizer、英文和长度规则 | 每源取32–64条QA，实际采样覆盖每源并解码图片；单图形状为 `[1,3,224,224]` |
| 6. 联合短训 | 使用正式模型、冻结编码器和AdamW，旧VQA＋新数据短训10–20步 | 每源实际进入训练；loss/梯度有限、参数更新，无OOM、无加载异常；不能用小模型CPU测试替代 |
| 7. 正式登记 | 更新 `dataset_info.json`；确认来源权重、训练配置和数据台账 | 明确落盘QA数、加载过滤后数量、实际采用的数据及比例 |

**验收分两层：**
- **数据可读**：转换、完整性验证、真实混合加载通过。
- **训练可用**：再通过正式模型GPU联合短训。单元测试通过、CPU反向成功、旧版本训练成功，都不能替代这一步。

图文实体包的结构验证与代码回归命令，在仓库根目录执行：

```bash
conda activate juice
python -m data.image_text_lmdb.repack --output-root <已完成的JFS实体包目录> --verify-only
python -m unittest tests.test_vqa_repack tests.test_vqa_normalization tests.test_cambrian10m tests.test_mixed_training
```

`--verify-only`适用于本项目图文整理器发布的完整包；其他格式使用对应adapter验收，不能套在任意bucket目录上。它全量扫描索引与QA，图片哈希/解码为抽样检查，**不等于所有图片逐张解码，更不等于训练测试**。

交付只需说明：**数据版本与split、原始/去重/落盘QA数及图片数、过滤后可用量、混合加载结果、GPU短训结果或“未做”、报告位置、待解决问题**。报告放JFS，README只留结论。模型相关过滤仍在每次训练启动时做，不保存额外筛选索引；调试不自动启动长训或改变正式配方。

大数据使用物理 `part_00000…` 分片，仍登记为**一个逻辑数据集**，不是按原始子来源分开。Cambrian本轮使用64个内容哈希分片槽：同图固定落入同一片，保留跨来源精确去重；每片大小不保证完全相等。训练从合并后的图像索引抽样，不把每片变成独立数据源或单独分配来源权重。**64是存储分片数，与GPU、训练rank和I/O线程数无关。**

## 去哪里查

| 问题 | 唯一入口 |
|---|---|
| 数据名称、规模和领域 | [项目数据总览](../README.md#数据概况汇报口径) |
| 来源实际路径、派生数据和报告位置 | [dataset_info.json](dataset_info.json) |
| 哪版训练实际选了哪些数据及比例 | [训练数据台账](TRAINING_DATASETS.md) |
| 各来源下载、转换与适配状态 | [处理状态](DATA_PROCESSING_STATUS.md) |
| 当前进度和下一步 | [TODO](todo.md) |
| 下载、转换、交付规范 | [数据处理指南](DATA_PREPARATION.md) |
| LMDB、原图、WebDataset如何选择 | [加载策略](LOADING.md) |
| 训练前全量加载如何加速 | [加载优化](../DATA_LOADING_OPTIMIZATION.md) |

## 保留的模块

| 目录 | 职责 |
|---|---|
| [image_text_lmdb](image_text_lmdb/README.md) | 自有图文转换、按图片数整理SAT/InfoVQA，以及统一Cambrian10M大包 |
| [juice_pretrain_vqa](juice_pretrain_vqa/README.md) | 原包下载、Cambrian整理及caption分离；保留命令兼容 |
| [bucket_vqa_lmdb](bucket_vqa_lmdb/README.md) | 既有bucket格式说明与只读检查，不重新转存 |
| [trajectory_datasets](trajectory_datasets/README.md) | Episode来源、目录catalog、动作与英文标注契约 |
| [trajectory_tasks](trajectory_tasks/README.md) | 可配置轨迹任务与内存窗口构造，和来源解耦 |
| [example](../example/README.md) | 一条真实ABC轨迹的七种任务示例，不是全量规模 |

可复用reader/adapter在 `juice/data/`，训练逻辑在 `juice/train/`；新增来源不复制训练器。源位置catalog、下载清单和分片引用清单可以保留，**不持久化训练筛选后的样本列表或数十亿任务窗口**。

## 扩展数据的边界

- 先查已下载文件和登记项，再按固定revision、split、文件清单补缺，禁止整库重复下载；新增下载只选明确的训练分区。
- InfoVQA的validation/test、历史评测包及COCO review继续隔离。SAT的 `train_static` 也是训练候选，但与 `train` 有大量重复，实体整理时按图片与问答共同去重；训练加载仍按本次tokenizer做文本检查。
- Caption与VQA分别登记，保留完整文本；不能改个类型名就加入当前VQA混训。多图任务须明确图像顺序，不当作普通单图或视频静默丢帧。
- ScienceQA优先复用已有Cambrian图片；PixMo/DataComp缺媒体、LVIS/Objects365和已停的Cambrian补包仍需单独确认，不自动恢复。
- 所有候选还需按实际用途核对跨库重复、评测隔离、许可与采样权重；登记成功不等于已经选入训练。

原始下载范围保存在 [public_data_sources.json](public_data_sources.json)、[public_data_media_sources.json](public_data_media_sources.json)、[cambrian_media_sources.json](cambrian_media_sources.json)及JFS冻结清单中；不再保留重复的历史下载流水账，也不据旧PID恢复任务。

## 维护约定

全部回归测试放在 `tests/`，统一由 `python -m unittest discover -s tests -t .` 发现。来源配置、探针隔离清单、任务样例和许可证是有效内容；只清理已结束的临时输出，不删除原包、已发布LMDB或运行中工作目录。
