# VisualWebInstruct

网页图文问答，LMDB 保留，但按用户要求不再用于训练。
2026-11-17 的 2 卡、32 worker 分片中，worker 2 的 2,375 条问答全部超过
12-token 答案窗口，训练第 10 步后因该分片无有效样本退出；这不代表全库无有效样本。
[适配器](../../../../juice/dataloader/vqa/visualwebinstruct/source.py)，[数量](../../README.md)，[进度](../../progress.yaml)。
