# JUICE 论文与阅读记录

本目录保存 JUICE 原论文及阅读记录，不存放训练配置或实验输出。

## 原论文

- 标题：JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces
- arXiv 编号：2610.28801
- 官方摘要页：https://arxiv.org/abs/2610.28801
- 官方 PDF：https://arxiv.org/pdf/2610.28801
- 本地 PDF：`JUICE_2610.28801.pdf`
- 下载校验记录：`download_manifest.json`；以该文件中的状态为准，`.part` 文件不是已完成的论文。
- 官方代码：https://github.com/Ced3-han/JUICE-Code
- 本仓库历史对照的官方代码提交：`1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`

下载日期：2026-11-05（UTC）；文件大小：25,333,875 字节，约 24.16 MiB。已检查 PDF 文件头、结束标记、交叉引用位置及内嵌标题，并记录 SHA256；未使用完整 PDF 解析器验收。

本地文件固定保存下载时的内容，不声称是持续更新的最新版。官方摘要页获取失败，未保存 HTML 快照，也未独立确认具体 arXiv 修订版本；详情见校验记录。

## 阅读入口

以下章节定位来自本仓库已有核对记录，后续阅读时应对照本地 PDF 确认：

| 主题 | 章节 | 本仓库现有记录 |
| --- | --- | --- |
| MM-RiT 模型结构 | §3.3、附录 A.3 | `../juice/model.py` |
| 训练目标与模态损失 | §3.4、附录 A.6.1，式 (11)–(15) | `../docs/MIXED_TRAINING_LOSS.md`、`../juice/train/loss.py` |
| 预训练阶段、数据来源与配方 | §4.1、附录 A.7 | `../data/JUICE_PRETRAIN.md` |

当前 uflow 的实现、库存和训练配方不等同于原论文；不能用本地修改后的配置反推官方实验。

## 后续记录约定

- 阅读笔记按主题放在本目录，写明论文版本、章节或页码。
- 区分原文结论、本仓库实现差异和待验证假设。
- 补充相关论文时记录标题、官方来源、版本、用途和本地文件名；不默认下载整份参考文献列表。
