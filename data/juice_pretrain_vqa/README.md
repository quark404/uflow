# JUICE 预训练 VQA 数据处理计划

更新日期：2026-10-27。**已启动下载与自动解压任务；训练配置未修改，VQA 适配器尚未实现。** 各来源、规模及下载入口见 `data/todo.md` §1。

## 当前下载任务

- 2026-10-27 06:20:49 UTC 首次启动；06:26:31 UTC 调整为独立下载 / 解压队列后续跑，当前 PID `2757599`。4 路下载、最多 2 路同时解压，解压不占下载槽位。
- 目标目录：`/jfs-public/smartauto/users/yaoting.huang-labs/Cambrian-10M/`；进度看该目录的 `download_status.json`，日志看 `download.log`。
- 脚本：`data/juice_pretrain_vqa/download.py`。固定 18 个文件的白名单；支持 HF 断点续传、SHA256 校验，拒绝压缩包越界路径 / 链接，成功后写解压完成标记。
- 同一目录有进程锁；任务结束后可在 `juice` 环境重跑 `python data/juice_pretrain_vqa/download.py --workers 4 --extract-workers 2`，复用已下载文件和已完成解压目录，不重复复制。
- 所有文件均为通用图像问答来源，不下载具身 VQA、动作轨迹或 SFT 专用图像包。**共享原始 JSONL 本身含其他来源与纯文本，后续加载时仍须筛选这 17 个图像前缀，不能整份无过滤投入训练。**
- `complete` 表示对应原文件校验及必要解压完成，不代表 VQA 适配、训练或 bucket 入库完成。压缩包暂保留，未自动删除，也不写入 bucket。
- 共享 JSONL 已下载并通过 SHA256；只读检查其前 2,000 行，均为 COCO 图像关联的 `human` / `gpt` 问答。此检查不代表已扫描全部来源，也未生成新的标注文件。

## 论文实际用了什么

- 论文：[JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces](https://www.alphaxiv.org/pdf/2610.28801)，核对了同编号的 [arXiv 正文](https://arxiv.org/html/2610.28801)。
- 附录 A.7 的 “Unified multimodal pretraining” 明确区分约 38M 图像描述对和 **Cambrian-7M 视觉理解监督**；本次只登记后者的问答部分。
- 论文没有逐项列出预训练 VQA 来源及数量；**17 个图像来源、逐项记录数来自本仓库** `docs/DATA.md` §4.3，并与 `configs/train/pretrain_siglip2.yaml`、`scripts/data/prepare_data.sh` 的 `s8` / `valrows` 步骤交叉核对。
- 17 个主要来源合计 **4,633,389 对**；另有复用 COCO 数据的 `cambrian_coco_valrows` 32,010 对，原配方总计 **18 个 QA 池、4,665,399 对**。这些是处理后的问答数，不是原始图片数；名称中的 `_x4` 不表示再乘 4。
- 独立下载的 `lmms-lab/VQAv2`、独立 ScienceQA MCQ 包，以及 ALLaVA / ShareGPT4V 长回答属于仓库的 **SFT** 配方，不额外加入本次下载清单。Cambrian 内的 `scienceqa` 仍包含在预训练清单中；不能据此断言预训练从未间接使用 VQAv2 来源的问答。
- 不包含 BLIP3o、JourneyDB、COCO caption，也不将论文评测表中的所有 VQA benchmark 当成训练数据。具身 VQA、动作轨迹不属于此次确认范围。

## 来源与初步分类

分类仅用于登记，具体内容需在实际读取样本后核对；这些名称首先是 Cambrian 的**图像路径前缀**，不一定对应一个独立原始数据集。

| 初步分类 | Cambrian 图像目录 |
|---|---|
| 通用自然图像问答 | `gqa`、`coco`、`lnqa`、`vizwiz`、`oodvqa`、`vg` |
| OCR、图表、文档理解 | `dvqa`、`ocr_vqa`、`docvqa`、`chartqa` |
| 合成场景推理、计数 | `clevr`、`tallyqa` |
| 科学图示、科学问答、病理图像 | `ai2d`、`scienceqa`、`pathvqa` |
| 图像质量与低层视觉问答 | `Q-Instruct-DB` |
| 底层来源与细分类待核实 | `hfdata` |

## 获取范围与落盘

- 只使用 [nyu-visionx/Cambrian-10M](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/tree/a087b9234c59bc6c64e7e4a091a6a618cb887132) 的固定 revision `a087b9234c59bc6c64e7e4a091a6a618cb887132`。
- 文件白名单：`jsons/Cambrian7M.jsonl`，以及上述 17 个目录各自对应的 `<目录名>.tar.gz`。**不下载全仓、不下载 allava 分卷，也不换成 Cambrian10M / withsystemprompt 标注。**
- 已通过 HF 文件元数据确认白名单文件存在，总下载大小约 **162.77 GB**；解压大小由运行状态逐项记录。原仓库文档中的 326 GB 是更大范围的 25 个图像来源，不是此次白名单的下载量。
- 当前任务沿用 `data/todo.md` 的代理与 `juice` 环境，下载到 `/jfs-public/smartauto/users/yaoting.huang-labs/Cambrian-10M/`；脚本固定上述 revision 和文件白名单，不执行全仓下载。
- 将图像包解压到该目录的 `extracted/`，先核对压缩包内部层级，确保原标注的 `image` 路径可以正确定位图片。JSONL 本身无需解压。
- bucket 最终路径尚未确定；迁移属于之后单独执行的入库步骤。已有 bucket 数据保持只读，不复制已有图片、标注或权重。

## 本框架如何适配（待实现）

1. **一份标注、按名称选择来源**：计划增加共享 `cambrian_vqa` 适配器，通过图像路径首段筛选来源；各来源共享原始 JSONL 和图像根目录，不生成拆分 JSONL 或 WebDataset。
2. **对话拆为问答对**：只保留有图片的行，将有效的相邻 `human` / `gpt` 轮次转为样本；同一图片的多个问题必须保留，不能沿用当前 caption 加载器的“按图片路径去重”。
3. **遵循预训练文本规则**：清理 `<image>`，按 v1 规则去掉题尾简短回答提示，构造 `Question: {question} Answer: {answer}`；使用既有 Flan-T5 tokenizer，答案保留 1–8 个内容 token，全文含 EOS 不超过 128 token，并校验问句前缀与完整文本的分词一致。
4. **保留 VQA 监督字段**：统一样本需携带 `dataset/source`、原记录与轮次 ID、`image`、`question`、`answer`、组合文本，以及 `answer_tok_start`、`answer_tok_end`、`n_content_tokens`。处理器需收到 QA 元数据；答案窗口按原预训练配置为 12，问句和图片作为条件，QA 行强制 I2T，而不是当普通 caption 随机分配任务。
5. **过滤与抽样在加载时完成**：清洗、轮次展开、token 检查和抽样只在内存中进行；图像按需只读原路径。原脚本的 1,024 行 probe 排除名单基于规范化 JSON 行的 SHA1，复用时必须在内存重现该规范化，不能直接对原 JSONL 行求 hash。
6. **先确定评测隔离策略**：原配方主 `coco` 池排除 COCO val2014/val2017 图像，但单独的 `coco_valrows` 又加入它们；TallyQA、VG、GQA 等也有跨来源重叠。是否严格复现或做更严格隔离需明确记录，过滤后数量不能再冒称原论文配方规模。

现状：原 WebDataset 处理链已支持 QA 字段，但当前本地直读链仅支持 image/caption，不能只新增一条 `dataset_info.json` 就宣称 VQA 已适配。本次仅记录上述改动需求，保留现有 ALLaVA baseline 不变。

## TODO

- [x] 核对论文预训练阶段与本仓库数据清单，登记 17 个来源和 COCO 额外池。
- [x] 核对固定版本的文件名与下载大小，启动白名单下载 / 自动解压任务。
- [ ] 完成全部下载、校验、解压与样本检查，以运行状态为准。
- [ ] 训练前确认实际选用来源、样本预算、许可和 COCO 验证图像隔离策略。
- [ ] 确认 bucket 目标后再迁移。
- [ ] 实现直读 VQA 适配、问答级去重 / 抽样及 QA 元数据传递。
- [ ] 验证数据加载，再单独提交集群 smoke；不在本地训练。

处理规则依据：`scripts/data/make_cambrian_mmu_jsonl.py`、`scripts/data/pack_cambrian.py`、`docs/DATA.md` §4.2–5。原脚本涉及生成新标注和打包图片，**只参考规则，不直接执行其写数据流程**。
