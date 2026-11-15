# JUICE Stage 1：历史核查

核查日期：2026-11-05。本页保留当时的数量与试验依据，不代表后续V0接入状态；
目前选源和缺口统一见 [数据手册](../../../data/vqa/pretrain.md)。

## 结论

**基础数据来源已经齐全，主要差距在有效选行、混合比例和全量训练接入，而非缺少另一套大型图像数据。**

四组 caption 的当前落盘量约为官方固定下载范围原始行数的 **99.9929%**。这一比例只衡量库存量，不证明文本、图像和训练分布完全相同。Cambrian 使用更新的 10M 标注，其候选 QA 更多，但短答过滤后是否覆盖官方相同 QA 尚未逐行确认。

## Caption 对比

| 来源 | 官方实际源记录数 | 当前 LMDB caption | 数量差 |
|---|---:|---:|---:|
| BLIP3o Long | 29,202,492 | 29,202,153 | −339 |
| BLIP3o Short | 4,766,724 | 4,766,690 | −34 |
| BLIP3o JourneyDB | 4,109,986 | 4,107,734 | −2,252 |
| COCO train2014 caption | 414,113 | 413,986 | −127 |
| 合计 | 38,493,315 | 38,490,563 | −2,752 |

官方配置的 caption 数量合计 38,527,099，不是精确源记录数：Long/Short 有近似计数，JourneyDB 配置比实际源记录多 88,000。不要因此补下载不存在的 88,000 条。官方还清理了 JourneyDB 的 14 张不可解码图片，故表中差额也不是精确缺失媒体清单。

当前 collection 的 train caption 包含 2,875 Long、1,815 Short、411 JourneyDB 和 1 COCO 物理成员。当前图片与 caption 数不是一一对应，例如 COCO 多 caption 共用图片；不能把 caption 行数称作唯一图片数。

目前没有证据需要补另一套 caption 来源。CC12M 原始 URL/caption 和 SA-1B 原始图像/mask 不能直接替代这些 BLIP3o recaptioned caption 训练目标。

## QA 对比

| 口径 | 官方 | 当前 |
|---|---|---|
| 标注版本 | Cambrian7M 固定 revision | Cambrian10M 新整理包 |
| train 来源 | 17 个来源组 | 原 16 来源 + COCO train 补充 |
| QA 数量 | 4,633,389 条短答训练记录 | 9,198,997 条候选，未按本轮模型规则全量过滤 |
| COCO QA | 634,889 条 train；另加入 32,010 条 val-image QA | 1,760,532 条 train 补充；保留已知 val/probe 隔离 |
| 逻辑来源组织 | 按原来源 manifest 配比 | 65 物理成员统一为一个 Cambrian collection |

17 来源为 GQA、COCO、LNQA、VizWiz、OODVQA、Visual Genome、DVQA、OCR-VQA、CLEVR、TallyQA、hfdata、Q-Instruct、DocVQA、PathVQA、ChartQA、AI2D、ScienceQA。

官方 packer 保留 1–8 answer tokens、总内容+EOS 不超过 128 tokens，使用 v1 提问模板及其 held-out 规则。本次独立验收沿用 12-token 答案窗口，因此不能宣称精确复现官方选行。当前 Cambrian 候选规模约为官方短答行数的 1.99 倍，**不是有效训练量翻倍的证明**。

若把所有库存直接拼接，QA 占比会从官方约 **10.74%** 增至当前库存约 **19.29%**。本次 1k 验收按 caption 89.3% / QA 10.7% 近似选择，不按五组等权、也不按几千物理分片等权；全量阶段还需做同样的来源调度。

不能为对齐官方行数而引入 COCO val-image QA。当前 COCO supplement 已排除已知 val/probe，但跨 GQA/VG/TallyQA 等来源的全局评测隔离仍未完全验证。

## 与当前训练的区别

此前讨论的 VQA+trajectory 配方不等于 JUICE Stage 1：官方 Stage 1 是纯图文预训练，含大量 caption，没有机器人动作域。库存已转换、已迁移、单源短测通过，都不等于它们已进入现有混合训练。

本次只新增独立数据入口，目标保留：

- Caption joint/T2I/I2T = 0.556/0.222/0.222；QA 强制 I2T。
- 图像/文本 loss 权重 = 1/0.25；答案窗口 12、尾部权重 0.1。
- 原完整 2.1B Stage 1 参考预算是 60k 更新、global batch 4096；1k/20 步验收不是这个预算，也不用于比较收敛。

## 本次已补充

- 仓库独立目录 `data/stage1/`：四 caption + 一个 Cambrian QA 联合清单，以及有界的 1k/20 步验收配置。
- 自有 JFS 发布入口 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/stage1_v1/dataset_info.json`；引用现有媒体，不重复复制 TB 级图像。
- 显式 train 准入和 collection SHA256；不修改原始 collection、总注册表、review 或活跃 VQA+trajectory 配方。
- 修正新入口的长 caption 处理差异：官方 WDS processor 截断超出 canvas 的 caption，而现有 LMDB adapter 默认丢弃。新增仅供 caption 显式选择的 `caption_overflow: truncate`，四组 Stage 1 caption 启用；其他清单仍默认 reject。截断由共享 processor 执行，保留 EOS/canvas 行为。英文和 unknown-token 筛选仍比官方入口更严，库存不能当作过滤后数量。

### 本次验收结果

- 五个 collection 的 SHA256 与新 catalog 一致；仓库与 JFS catalog 内容一致。
- 所有 train 成员的元数据汇总符合表中库存。33 个跨位置抽样物理成员通过完成标记、身份及文件大小检查；Cambrian 同时核验其声明的 marker SHA256。另有 Long 全部 2,875 成员通过元数据/大小检查；随后停止其他来源的全成员检查，避免持续占用 JFS 元数据 I/O。
- 四 caption 来源各 8 条、Cambrian QA 8 条，共 40 条实际解码和张量处理通过；图像 batch `[40,3,224,224]`，文本 `[40,128]`，8 条 QA 均被强制 I2T。这组检查使用原默认 overflow 行为。
- 新截断选项另外检查真实 Long 的一个物理成员：16 条均解码成功，其中 **10 条超出 canvas 的 caption 得到保留、截断并保留 EOS**。这只是局部功能检查，不能推断全库超长文本比例。
- `tests.dataloader.common.test_lmdb_vqa` 的 33 项测试通过，包括新增的显式截断、默认 reject、EOS 和无效选项回归；`git diff --check` 通过。
- 独立验收配置 dry-run 通过。**没有执行完整 1k 联合加载、20 步 GPU 训练、全量图像解码或全量媒体 SHA256 重算**；不以抽样通过声明全量训练准备完成。

JFS 简要验收记录：`stage1_v1/validation.json`。

## 全量阶段真正还差什么

1. **有界内存的全量读取**：当前 `juice/dataloader/vqa/raw.py` 的初始化将全部记录载入内存，worker 又构造全库 shuffle 索引。不能把 `train_dataset_samples` 改成 0 后直接开长训。应先做流式读取或等效的有界采样，避免 CPU 内存/初始化风险。
2. **过滤后的来源分布**：在真实 tokenizer、短答规则和重复处理之后，重新量化有效 caption/QA，匹配约 89/11 的目标，不按未经筛选的库存调度。
3. **全局评测隔离**：保持官方已有的验证污染不被复刻，核对跨来源评测图像；当前入口不声称零泄漏。
4. **纯图文验证和资源验收**：现有内置 held-out validation 只支持 mixed_training；后续需要适配纯 Stage 1 验证。未完成全量流式/GPU 验收前，不启动 60k 长训。

当前 2.1B 验收配置 dry-run 的模型状态下界约 50.45 GB/rank，还不含编码器、激活和缓冲区；micro=1 也不能单独解决这个状态内存问题。此配置不是单张 5090 的训练承诺。

这些是下一轮 Stage 1 工程工作，不需要先补 Stage 2 或继续下载 SA-1B/CC12M。

## 证据与限制

- 本地固定官方 git 对象 `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`：官方 `docs/DATA.md` 的 Stage 1 表及 actual-row 更正、`configs/train/pretrain_siglip2.yaml`、`scripts/data/prepare_data.sh`。
- 本地论文 `docs/references/juice/JUICE_2610.28801.pdf` 及已有附录 A.7 文本缓存。未确认 unversioned PDF 的具体 arXiv 修订号；本次网页请求未返回可用结果，不声称重新核验了远端最新版本。
- 自有 JFS `image_text_lmdb_v1/collection.json` 和 Cambrian `combined-jfs/collection.json`：本次 catalog 锁定其 SHA256；当前数量从 train 成员元数据汇总。
- `data/vqa/pretrain.md`：此前迁移及短测证据入口。来源覆盖不等于逐条标注一致，有限抽样也不等于全量图片解码。
