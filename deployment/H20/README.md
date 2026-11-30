# H20 平台规格与目录

本目录维护 H20 平台的环境、配置基线与提交器实现。锁文件编译发布后，使用 [`train_recipe submit`](../../scripts/launch/README.md#1-集群训练) 直接提交。

## 1. 目录结构

```text
deployment/H20/
├── environment/       # Conda、Dockerfile 与运行时依赖
├── configs/           # H20 训练配方
├── submit/            # 集群提交器与存储分发（submit.py / launcher.py / environment.py / job_storage.py）
├── scripts/           # 本地训练与专项消融脚本
└── optimization/      # H20 性能基线结论
```

## 2. H20 硬件基线与 Profile

| 规格 | Profile | `micro_batch_size` | `grad_accum_steps` | Global Batch |
| --- | --- | ---: | ---: | ---: |
| 廊坊 4×8 H20 | `h20-4x8`（别名 `lfh20-4x8`） | 64 | 2 | 4096 |
| 北京 1×2 H20 | `h20-2g` | 64 | 2 | 256 |

- **激活重计算**：H20 基线关闭轨迹激活重计算（`trajectory_checkpoint_every=0`）；32 卡由 [Profile](../../scripts/launch/cluster_profiles.yaml) 设置，双卡基线须在配方中显式设置这三项。
- **环境与输出**：PyTorch `2.8.0+cu128`（安装见 [docs/install.md](../../docs/install.md)）；输出写 `/job_data/` 下独立目录，TensorBoard 写 `/job_tboard/<run_name>/`。
