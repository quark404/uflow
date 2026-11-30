# 5090 平台规格与目录

本目录维护 RTX 5090 平台的配置基线、提交器实现与本地烟雾脚本。锁文件编译发布后，使用 [`train_recipe submit --profile lf5090-4x8`](../../scripts/launch/README.md#1-集群训练) 直接提交廊坊 32 卡作业。

## 1. 目录结构

```text
deployment/5090/
├── configs/           # 5090 训练配方与任务权重
├── submit/            # 集群提交器（submit.py / launcher.py / sdk.py / cluster_storage.sh）
├── scripts/           # 本地双卡烟雾测试（run_local_validation.sh）
└── optimization/      # 5090 性能基线结论
```

## 2. 5090 硬件基线与 Profile

| 项目 | 5090 选定规格 |
| :--- | :--- |
| **可用 Profile** | `lf5090-4x8`（廊坊 32 卡）、`lf5090-1x8`（廊坊 8 卡），定义于 `scripts/launch/cluster_profiles.yaml` |
| **32 卡 Batch & LR** | `micro_batch_size=8`，`grad_accum_steps=16`（`global_batch=4096`）；Warmup `5k`，峰值 `4e-4` Cosine 降至 `1e-6` |
| **显存与吞吐** | 开启 `torch.compile`、`trajectory_checkpoint_every=2`（`micro=8` 必开）、BF16 梯度压缩、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **镜像与路径** | 当前固定镜像已内置 APSW 3.46.1.0；EEF8 配方按需附加 `--fk-wheels`。输出写 `/job_data/juice_train/<run>/`，TensorBoard 写 `/job_tboard/<run>/`，编译缓存写节点 `/tmp` |
