# Cambrian10M

聚合图文来源，包含 VQA 与 caption；不同原始集合的监督和图片可能与独立源重叠。
目前单图训练使用已发布的分片集合，数量与过滤口径见[总表](../../README.md)和[参考数据说明](../../pretrain.md)。

- [适配器](../../../../juice/dataloader/vqa/cambrian10m/source.py) / [注册路径](../../datasets.json)
- [annotation.json](annotation.json)：原始标注下载计划，不是训练集。
- [media.json](media.json)：扩展媒体下载计划，部分只供复核，不自动纳入训练。
- [处理收据](../../processing.json)：分片转换及发布历史。
