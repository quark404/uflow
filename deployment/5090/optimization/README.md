# 5090 当前基线

图文协议为 `language_protocol: pre`：128文本槽、12答案窗、联合QA编码、
question-only条件及PAD-tail监督；caption保留三任务。
具体契约见 [V/L对齐](LANGUAGE_ALIGNMENT.md)，入口见 [部署说明](../README.md)。

## 保留的设置

| 项目 | 设置 |
|---|---|
| micro | 新启动统一8；accum按目标batch配置，global batch=GPU×micro×accum |
| batch4096 | 32卡×micro8×accum16 |
| 轨迹显存 | `trajectory_checkpoint_every=2`，仅重算每第二个轨迹联合块 |
| 计算 / 通信 | 主模型compile、BF16梯度通信、gradient bucket view；新运行需显式设为cuDNN SDPA |
| 数据 | 图文worker tokenize与文本合批；ABC及HWM轨迹batched，两帧共用一次图像LMDB事务 |
| 初始化 | 32 preparation ranks×16 I/O；训练媒体按需从bucket读取 |
| 常规loader | 每GPU每个DataLoader workers16/prefetch32 |
| 正式监控 | 每1,000步固定验证，每5,000步保存；保留所有checkpoint |

轨迹重计算从旧JUICE-Code已验证实现迁移，模型参数、loss、QA编码、动作归一化不变；
图文分支、验证/no-grad不重算。BF16仅压缩通信缓冲，有舍入误差，不改变优化器状态精度。
不默认开启延后指标归约、额外copy stream、EMA缓存或GC freeze。
现有部分 YAML 未指定 `mmrit_sdpa_backend`，会使用代码默认的 `auto`，提交时需显式覆盖为 `cudnn`。

## 预取观察

两卡micro8/accum16、workers16的101–159步，prefetch16与32分别为
4.53和3.55秒/步；超过5秒的步数分别为16和1。两次运行的bucket缓存及
I/O状态未受控，该结果不代表32卡或长期训练的确定收益。
prefetch32会增加数据队列内存，启动前检查主机内存和共享内存。

## 当前验收边界

- 当前20来源图文不启用跨库去重索引，不保证跨来源验证隔离。
- 轨迹按完整episode隔离验证，不用验证帧拟合XYZ。
- GC和bucket图片读取会出现长尾；不凭一次短测外推40k频率，不启用未经resume验收的freeze。
- 流式worker游标不保证精确续训；短测loss下降不等于VQA准确率或机器人成功率。
- 大规模训练前检查bucket输入、归一化表、共享内存及文件句柄。
