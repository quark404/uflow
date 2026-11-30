# 实验与评测台账

> 仅记录当前活跃的训练与评测任务，用于快速核对集群 Job ID、实验变量与产出权重。

## 1. 训练任务（Training）

| 实验名称 | 集群 / 规格 | Job ID | 核心特点（视角 / 表示 / 精度 / 步数） | 状态 | 备注 / 权重路径 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mixstate-fp32ddp-15k` | 廊坊 H20 (1×2) | `<待填>` | 单视角 `top` · 16D `mix-state` · `ddp_bf16_compress=false` · `8w/p8/t8` · 15k | Queuing / Running | 对照 `7f7ece16ba90` 的 FP32 DDP 消融 |
| `mixstate-fp32ddp-30k` | 廊坊 H20 (1×2) | `<待填>` | 单视角 `top` · 16D `mix-state` · `ddp_bf16_compress=false` · `8w/p8/t8` · 30k | Queuing / Running | 30k 长训对照 |
| `clean2500-3view-mixstate-local-15k` | 本地 2 卡 | `local` | 三视角 `t_mosaic_3view` · 16D `mix-state` · 15k | Running / Done | `/jfs-public/.../clean2500-3view-mixstate-local-15k`（已有 5k/10k） |
| `mixstate-bf16ddp-15k`（基线） | 廊坊 H20 (1×2) | `acloud-langfang-7f7ece16ba90` | 单视角 `top` · 16D `mix-state` · `ddp_bf16_compress=true` · 15k | Done | 历史基线对照 |

## 2. 评测任务（Evaluation）

| 评测名称 | 评测对象（Checkpoint / 分支） | 评测基准 | Job ID | 状态 / 结果 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 单视角 15k 基线评测 | 单视角 15k `model` | RoboTwin 2.0 (10k) | `acloud-langfang-5ab2d1e46b08` | Done (`33.34%`, 9,963/10k) | 6 次 IK 限位异常致 27 pending（已在 `065ebf78` 修复） |
| 三视角 10k 修复版评测 | 三视角 10k `ema_fast` | RoboTwin 2.0 (10k) | `aidc01-75e9446021b0` | Done (`30.17%`, 9,500/10k) | 未传 prepared seed cache 致 458 环境异常，需重跑干净对照 |
| 三视角 10k 原版评测 | 三视角 10k `ema_fast` | RoboTwin 2.0 (10k) | `aidc01-a02b11853f0d` | Failed (0/10k) | 镜像缺 `lmdb`（已在 `065ebf78` 延迟导入修复） |
| `<新评测名>` | `<Bucket ckpt 路径 / ema>` | RoboTwin 2.0 / VQA | `<待填>` | Queuing | 注明是否使用 `prepared_seed_cache_10k` |

## 3. 维护约定

- **状态统一**：`Queuing` / `Running` / `Done` / `Failed` / `Cancelled`。
- **核心特点只写变量**：默认省略固定项，重点标出视角、表示（`EEF8`/`joint`）、DDP 精度、步数与关键改动。