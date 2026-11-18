# JUICE 参考资料

| 文件 | 内容 |
|---|---|
| [JUICE_2610.28801.pdf](JUICE_2610.28801.pdf) | JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces，本地论文 |
| [download_manifest.json](download_manifest.json) | 2026-11-05 下载记录与校验状态 |
| [stage1-gap.md](stage1-gap.md) | 2026-11-05 的历史数据核查，不代表当前选源 |

历史代码对照提交为 `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`。
本地论文保留下载时的内容，不自动跟随 arXiv 更新；具体版本及下载限制以 manifest 为准。

阅读定位：模型结构 §3.3 / 附录 A.3，训练目标 §3.4 / 附录 A.6.1，预训练数据 §4.1 / 附录 A.7。
当前实现见 [架构](../../architecture.md)、[损失](../../loss.md)，当前数据缺口见 [参考数据](../../../data/vqa/pretrain.md)。
动作流、轨迹任务和本项目的归约扩展不能直接归因于原图文论文。
