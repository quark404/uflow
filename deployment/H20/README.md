# H20 平台规格与目录

本目录维护 H20 平台的环境、配置基线与集群提交适配。锁文件编译发布后，统一使用 [`train_recipe submit`](../../scripts/launch/README.md#1-集群训练) 直接提交。

## 1. 目录结构

```text
deployment/H20/
├── environment/       # Conda、Dockerfile 与运行时依赖约束
├── configs/           # H20 训练配方基线
├── submit/            # 集群提交器与存储分发（submit.py / launcher.py / environment.py / job_storage.py）
├── scripts/           # 本地运行与历史专项消融脚本（非标准锁版提卡入口）
└── _archive_/         # 已废弃的历史 H20 仿真脚本（待清理，禁止用于新作业）
```

## 2. H20 硬件基线与 Profile

| 规格 | Profile | `micro_batch_size` | `grad_accum_steps` | Global Batch |
| :--- | :--- | ---: | ---: | ---: |
| 廊坊 4×8 H20 | `h20-4x8`（别名 `lfh20-4x8`） | 64 | 2 | 4096 |
| 北京 1×2 H20 | `h20-2g` | 64 | 2 | 256 |

- **吞吐与防长尾默认项（`h20-4x8` 生产验证）**：关闭轨迹激活重计算（`trajectory_checkpoint_every=0`），启用 `torch.compile`、`trajectory_io_threads=12`、异步 H2D（`mixed_pin_memory / mixed_non_blocking / mixed_copy_stream = true`）与 `gc_after_first_step=collect`（定义于 `scripts/launch/cluster_profiles.yaml`）。
- **环境与输出**：PyTorch `2.8.0+cu128`（安装见 [docs/install.md](../../docs/install.md)）；输出写 `/job_data/` 下独立目录，TensorBoard 写 `/job_tboard/<run_name>/`。