# Clean2500 图像 loss 消融

在空闲 H20 的 4/5、6/7 卡分别串行运行 `lambda_img=0.8→0.5`、`0.3→0.1`。一组失败时不启动该组的下一次训练。
使用独立源码快照和 bucket 只读数据、索引及 Clean2500 的训练集 XYZ 统计，不修改集群任务。

```bash
~/miniconda3/envs/uflow-h20/bin/python deployment/H20/scripts/clean2500_lambda/run.py start
```

配置与集群 Clean2500 EEF8＋state 五任务一致：权重 `0.6/0.1/0.1/0.1/0.1`、micro64/accum2、
15k 步、cosine LR `1e-4→1e-6`、warmup 1k；workers16/prefetch32，开启 compile、cuDNN、
精简占位和 worker 整理，每 1k 步验证、5k 步保存、20 步记录并启用 TensorBoard。
实际配置、日志、状态和事件均写入命令输出的 JFS 目录；源码快照位于 `~/uflow-operations/`。
