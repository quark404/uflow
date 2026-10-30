# 集群提交与验收

本文只维护提交方法与验收规则。**每版用了哪些数据、job ID、运行状态及 JFS 证据只在[训练数据台账](../data/TRAINING_DATASETS.md)维护**，不在多个文档复制状态日志。

## 保留的入口

| 入口 | 用途 |
|---|---|
| `mixed_h20.py`＋`submit_cfg_mixed_h20_32gpu.json` | 当前全量 VQA＋ABC 混训；4×8 H20，先验收再恢复长训 |
| `smoke.py`＋`submit_cfg_smoke_4gpu.json` / `submit_cfg_smoke_8gpu.json` | 可选 V/L 基础环境检查，不是完整三模态混训 |
| `install_runtime.py`＋`constraints-h20.txt` | 统一安装/检查关键依赖；禁止替换底座的 Torch、torchvision、NCCL |
| `Dockerfile.h20` | 基于固定 digest 构建 uflow 依赖层；不打包模型和训练数据 |

训练超参数放 `configs/`；提交 JSON 只管理资源、镜像、上传和启动；所有训练复用 `juice.train.trainer.train`，不复制训练循环。开发机使用标准 `scripts.train.train`，不再维护旧 VQA 专用 shell 启动器。

镜像选择、版本对比、构建方法与验证边界统一见 [容器环境](../docs/INSTALL.md#集群镜像)。历史 5090 提交模板已删除，通用小主干 smoke 与其回归测试仍保留。

其他开发机（包括 5090）使用 `scripts.train.train`，先 `--dry-run` 再实机短测；不要删除 `mixed_h20.py` 的 H20/32-rank 门槛冒充通用启动器。新机器的显存与分片限制见 [训练手册](../docs/TRAIN.md#迁移到-5090-等新机器)。

## 当前混训流程

1. **运行时、资源与数据检查**：先安装/检查固定依赖，再启动 4 节点×8 H20。输入 bucket 只读；验证 JFS 真挂载、开发机标记与节点间互读，逐节点检查模型、LMDB、WAM 和源清单；失败退出，不回退到 home 或 `/job_data`。容器 GPU 可用不代表 FUSE 模型路径可读，须使用实际训练身份验证。
2. **全量准备**：32 个现有 rank 在 CPU/Gloo 阶段分工读取，每 rank 16 个 I/O 线程，每节点最多 128 个线程。rank 不是 CPU 核数；本地四卡用 4 rank×16 I/O，不另做 32→4 进程交接。
3. **100 步验收**：完整 V/L/A、AdamW、双 EMA，micro4 / accum4 / global512。要求 loss/梯度有限、归约恒等式正确、所有来源/任务有曝光，且平均完整训练 step **严格低于 4 秒**。失败不自动缩模型、改优化器、降 micro 或重提任务。
4. **同一分配内恢复**：先保存 checkpoint，再恢复模型、AdamW、双 EMA，从第 101 步继续；不重新申请 GPU。每次启动/恢复重新筛选，不使用持久化过滤索引，不承诺与不间断流逐样本一致。
5. **按实测控制预算**：内部总预算约 24 小时，含两次数据准备、初始化和保存，不含排队/镜像安装；平台 25 小时硬上限。计入 5% 单步余量和恢复/保存预留，最终步数写 `calibration.json`，配置中的 30,000 只是占位值。

每节点 CPU/内存以平台实际返回为准，不由 GPU 数推断。加载性能见[数据加载报告](../DATA_LOADING_OPTIMIZATION.md)，GPU 性能见[训练性能报告](../TRAINING_PERFORMANCE.md)；单机短测不替代四节点验收。

## 提交与输出

从仓库根目录执行；模板默认 `execute=false`、`JUICE_CLUSTER_IO_CONFIRMED=0`，下列命令不会直接申请正式训练资源：

```bash
conda activate juice
RoboOrchardJob-AIDISubmit submit_from_config --config training_submit/submit_cfg_mixed_h20_32gpu.json
```

真实提交使用唯一 run name 和 JFS 私有源码/配置快照，先确认只读输入与资源权限，并查询已有任务避免重复提交。平台已分 rank 时不能在每个 rank 中再启动 torchrun。SDK 上传目录的落点、依赖 user-site 和相对路径由模板处理，不在开发机或 bucket 中安装依赖。

| 证据 | 含义 |
|---|---|
| 冻结源码、实际配置、`run_manifest.json` | 当次代码与数据选择；后续工作树修改不影响它 |
| `log.jsonl`、`result.json` | 实际 step、loss、性能和停止原因，不用 job ID 代替训练验收 |
| `calibration.json` | 100 步实测与长训预算 |
| `checkpoints/` | 完整训练状态，成功原子保存新文件后删除旧文件，只保留最新一份 |
| `monitor_summary.json` / `monitor_result.json` | 提交目录中的状态回查 / 终态结果；排队不等于起训 |

可能含密码的 SDK 回执和实际提交配置只放 JFS 私有目录，不进入 Git、不打印凭据。源码快照不是数据索引。环境和模型路径见[安装说明](../docs/INSTALL.md)，通用 CLI、保存恢复语义见[训练手册](../docs/TRAIN.md)。

## 历史验收与故障结论（2026-10-26）

`aidc01-3fd55865d784` 完成 8×5090 小主干的 20 步＋恢复 2 步检查：132,580,736 参数，仅 V/L，非当前完整模型。旧运行目录为 `/job_data/juice_smoke/base_vl_smoke_small_8gpu_5090_20261026_11`，不能假定产物已迁到 JFS。

之前的安装、IPC 路径、显存预检和进程组生命周期问题已有对应实现与回归测试，不再逐次保留失败提交流水账，也不执行历史 `execute=true` 配置。
