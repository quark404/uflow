# ALLaVA

图像描述来源分 LAION 与 VFLAN，分区和处理状态分别维护，不能将两个变体当作同一批已验收数据。
[适配器](../../../../juice/dataloader/vqa/allava/source.py)，[分区](../../datasets.json)，
[缺图与转换记录](../../progress.yaml)；Instruct 标注不能自动当作已接入 caption 训练。
LAION 转换使用专属图片检查：缺失或解码失败时排除该图片对应的整条标注并汇总计数，
不以 ZIP 中的图片替换；原文完整写入 LMDB，128/12 筛选只在读取时进行。
