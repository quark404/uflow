# H20 训练优化结论

## 最终选择

当前约 1B 混训配方使用 bucket 全量图文数据和 ABC-130K，保留完整三模态、AdamW 和双 EMA。
选用 `micro64`、`workers16 / prefetch16`、cuDNN SDPA、DDP 100 MiB bucket，以及轨迹当前帧和未来帧视觉合批编码。
完整配置见 `deployment/H20/configs/local_1b_bucket.yaml`；该历史 ABC 多机配方沿用 prefetch16，
新图文＋RoboTwin 多来源任务设置 prefetch32，两者数据不同，不能直接比较性能。

## Batch 准备

混训默认启用 `mixed_compact_features` 和 `mixed_worker_prepare`：减少视觉、文本占位的 CPU 整理和传输，
并在 DataLoader worker 提前整理轨迹 action/state 和 mask，图像仍以 uint8 预取。worker 整理依赖
`mixed_worker_tokenize`；将两个新开关同时设为 `false` 可回退。非混训默认关闭。

真实 bucket 图文＋RoboTwin 多来源混训，双 H20、micro64 / accum2、workers16 / prefetch32，
三组串行各 200 步，训练及固定验证均完成：

| 配置 | 11–199 步均值 | 中位数 | P95 |
|---|---:|---:|---:|
| 原始基线 | 3.623 s | 2.989 s | 4.932 s |
| 精简占位 | 3.031 s | 2.484 s | 4.771 s |
| 精简占位 + worker 整理 | 2.453 s | 2.278 s | 3.808 s |

合并方案平均步耗比基线低约 32%；显存峰值均约 69.69 GiB。统计不含启动、编译、验证及日志写入，
三次串行单次测试可能受到共享负载和缓存影响；5090、多机及长期收敛尚未用此方案验证。
结果位于 JFS `uflow-training/2026-11-18/prefetch-ab-1725/`。

### 双优化后的串行消融

相同源码、数据、训练配置和固定验证集，双卡串行各 200 步，只更改一项方案：

| 配置 | 11–199 步均值 | 中位数 / P95 | 样本/秒 | 相对基线步时 |
|---|---:|---:|---:|---:|
| 双优化基线 | 2.453 s | 2.278 / 3.808 s | 104.4 | — |
| EMA 参数缓存 | 2.670 s | 2.406 / 5.156 s | 95.9 | 慢 8.9% |
| 固定内存 + 异步传输 | 2.703 s | 2.442 / 5.209 s | 94.7 | 慢 10.2% |

两项均未显示收益，暂不并入基线。P95 使用最近秩法，吞吐按 global batch 256 / 平均步时计算。
基线使用 GPU 4/5，消融使用 GPU 0/1 且降低 CPU 优先级，GPU、共享负载和 I/O 差异使结果不能严格归因。
结果位于 JFS `uflow-training/2026-11-18/h20-ablation-serial-195348/`，运行脚本保存在对应
`~/uflow-operations/h20-ablation-serial-195348/` 快照。

| 优化项目 | 优化前 → 优化后 | 是否采用 |
|---|---|---|
| 注意力和 DDP bucket，双卡 accum2 | 默认 SDPA + 默认 bucket：2.722 秒/步、72.301 GiB → cuDNN SDPA + 100 MiB：**2.456 秒/步、69.624 GiB** | 是；1B 本机及新多机配方，历史 3B 配方也配置了这两项 |
| 轨迹视觉编码，双卡 accum4 | 分开编码：5.131 秒/步、99.8 样本/秒 → 当前帧与未来帧合批：**4.893 秒/步、104.6 样本/秒** | 是；1B 本机及新多机配方 |
| 数据预取，双卡 | workers16 下 prefetch4 / 8 / 16：3.217 / 2.925 / **2.801 秒/步** | 1B 选 workers16 / prefetch16 |
| pinned memory + 异步拷贝 | 5.131 → 5.256 秒/步 | 否 |
| 延后轨迹指标归约 | 4.989 → 4.977 秒/步 | 否，收益不明显 |
| DDP bucket 200 MiB | 4.989 → 4.992 秒/步 | 否，保留 100 MiB |
| 轨迹文本去重 / 仅编码 QA 前缀 | 2.713 → 2.703 / 2.734 秒/步 | 否，收益不明显 |
| 动作与图像并行读取、跨样本额外合批、事务复用及更多句柄 | 未证明稳定的端到端收益 | 否；保留独立 CPU 读取诊断工具 |

上表数据来自单机双 H20、约 1B 模型的全量数据单次对照：预取测试各 300 步，其余各 200 步；时间均为第 11 步之后的含日志墙钟平均值，不包含启动、验证和 checkpoint 保存。共享负载和缓存会影响结果，不应将每项差异视为严格因果。
表中的跨样本额外合批不同于当前配方的**单样本多帧批读**（`trajectory_image_read_mode: batched`），也不同于已采用的视觉编码合批。

## 最终性能

| 场景 | 配置 | 结果 |
|---|---|---|
| 双 H20 | micro64 / accum2，global batch 256 | 2.501 秒/步，约 102 样本/秒 |
| 双 H20 | micro64 / accum4，global batch 512 | 4.903 秒/步，约 104 样本/秒 |
| 四 H20 | micro64 / accum4，global batch 1024 | **5.217 秒/步，约 196 样本/秒，峰值显存 70.15 GiB** |

均为 200 步测试的第 11–200 步，含日志、不含初始化、验证和保存。两卡、四卡的 batch 不同，不能仅凭步耗时比较加速；短测 loss 有限不代表长期收敛。最新 32 卡 accum2 和 16 卡 accum4 均为 global batch 4096，已提交但多机性能及 TensorBoard 页面仍须实际运行验证。

## RoboTwin micro64 验收

2026-11-14在GPU6用998.7M模型、EEF8 action＋同表示state、VL→A测试；
随机选1,000条轨迹，900条训练、原固定100条验证，输入只读bucket，归一化不变。
`micro64 / accum2`、global batch128、workers16/prefetch16、H16、text128，AdamW及双EMA不变。

| 设置 | 结果 |
|---|---|
| `compile_model=false` | 首步CUDA OOM，已分配93.88 GiB；不是他人占卡或数据准备失败 |
| 仅改为`compile_model=true` | 20步完成；第11–20步平均**3.370秒**、中位数3.002秒，峰值分配**69.673 GiB** |

首步编译耗时143.273秒，不能混入稳态耗时；第10/20步固定验证耗时4.876/2.692秒，
训练与验证事件均已回读确认。记录在JFS当天`robotwin_micro64_gpu6_1k_234221/summary.json`，
完整配置和日志在`compiled64/smoke/`。这是单卡policy有界验收，不代表全量、多任务或多机吞吐。
本地入口用`UFLOW_GPU_DEVICES=6 UFLOW_EPISODES_PER_SOURCE=1000 UFLOW_MICRO=64 UFLOW_ACCUM=2`
并显式设置`UFLOW_COMPILE_MODEL=true`；EEF8统计文件通过`UFLOW_EEF8_XYZ_STATS`传入。

## 复现和诊断

```bash
export UFLOW_RUNTIME_SITE=/path/to/runtime-site
export UFLOW_SOURCE_DIR=/path/to/frozen/source
UFLOW_GPU_DEVICES=4,5 UFLOW_MICROS=64 UFLOW_ACCUM=2 UFLOW_STEPS=200 \
  bash deployment/H20/scripts/run_local_1b_2gpu.sh /path/to/jfs/run validation_every=200
```

输出默认按日期保存在 JFS，输入 bucket 只读。该示例在第 200 步执行固定集验证；修改 `UFLOW_ACCUM` 可比较 accum；
`run_loader_2rank.sh` 为独立 CPU 读取诊断，不启动 GPU 训练。
一次性矩阵启动器、额外 I/O monkeypatch 及其专属测试已删除，诊断不改变训练主线。
具体提交方式见 [H20 训练入口](../README.md)。
