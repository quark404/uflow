# 5090 优化结论

## 最终选择

采用 O05CL：compile、worker tokenize、T5 文本合批，workers=4、prefetch=4。训练仍使用原随机索引、来源权重、留出和轨迹读取，不改数据或损失。GF 冻结、VQA 紧凑索引、轨迹 LMDB 批量读取、pin/copy stream、EMA 缓存及其他候选均不默认启用。V0 图文流式读取的设计与实验限制见 [图文流式说明](IMAGE_TEXT_STREAM.md)。

以下均为**两卡**、micro=2、accum=8、global=32、五源 VQA + ABC 轨迹；平均耗时为 `(elapsed[末步] - elapsed[100]) / (末步 - 100)`，样本/s 为 `32 / 平均耗时`。不同任务使用不同节点，结果是单次观测，不足以将全部差异归因于某个开关，也不证明模型质量。

这些历史性能测试使用学习率 `1e-5`、warmup 100 步；正式配方已改为 `4e-4`、warmup 5000 步，历史结果不证明新学习率的收敛稳定性。

| 对照 | 窗口 | s/step | 样本/s | 结论 |
|---|---:|---:|---:|---|
| O05C | 101–500，400 步 | 1.310 | 24.42 | compile + worker tokenize |
| **O05CL** | 101–500，400 步 | **1.248** | **25.64** | 增加文本合批，观测吞吐高 4.96% |
| workers=8 | 101–500，400 步 | 1.281 | 24.97 | 未优于 O05CL，不增加 worker |
| G0 原 GC | 101–2000，1900 步 | 1.327 | 24.12 | 3 个 >2s 长步 |
| GF 首步清理并冻结 | 101–2000，1900 步 | 1.228 | 26.06 | 0 个 >2s 长步，但不能据此投入长训 |
| 轨迹原双线程读取 I0 | 101–4000，3900 步 | 1.293 | 24.75 | 常规路径 |
| 轨迹 LMDB 批量读取 IB | 101–4000，3900 步 | 1.194 | 26.80 | 跨节点一次观测，未证明批量读取造成提速 |

I0/IB 对应 `nvidia-smi` 双卡采样均值为 59.53%/63.91%；采样包含通信等活动，不等于有效算力利用率。workers=8、图像读取和 GC 对照均不能排除节点与缓存差异。O05C 可通过关闭 `mixed_merge_text` 回退；参考配置保留在 `../configs/performance/`。

## 长尾与风险

- 已捕获约 15–20 秒的 Python generation-2 GC 与训练长步重合：编译产生大量临时对象，常驻元信息也扩大扫描范围；这不是每步遍历全部数据。DDP 等待会放大单 rank 停顿。
- GF 在 2000 步诊断中消除已观测长步，但首步清理约 18 秒，并改变对象回收生命周期。AB/BA 各完成一个 2500 步首阶段及验证、checkpoint/TensorBoard 回读，随后由用户要求停止；**同卡反向阶段及恢复验收未完成**，不能保证 40k 内存或恢复安全。
- 轨迹读取也出现独立、成簇的偶发长等待，慢例主要落在 LMDB get；正常步不会都被读取拖慢。批量读取和顺序读取的同节点小样本像素一致，但跨节点训练对照不足以证明因果。
- VQA 紧凑索引在真实小样本及 CPU 两步混训中通过样本、留出、验证和恢复等价检查；全量内存峰值、GPU 吞吐和长跑尚未验证，默认关闭。不更改 bucket。
- 普通步 GPU 空闲间隙未完全定位；现有 GC/IO 结果不能外推 40k 中的长尾次数，也不能证明模型质量不变。

## 证据和后续

- O05C/O05CL：`.output/cluster_submit/o05_followups_debug_20261105/comparison_snapshot_20261105T140827Z.json`，SHA256 `bef35cc00ff3815155ae272bdd8177052d107b49009d4dfce07a3d715e765aef`。
- GC：`.output/cluster_submit/o05cl_gc_followup_20261105/analysis_20261106T022030Z/summary.json`，SHA256 `88d1cea895f4d95f6c8b5430c9ede1f0caed8f3d8166c0829b3c4c9bd79d9574`；AB/BA 停止前摘要位于 `.output/cluster_submit/o05cl_gc_lifecycle_20261106/partial_results_20261106T0612Z.json`。
- 图像：`.output/cluster_submit/o05cl_image_io_20261106/analysis_20261106T050130Z/` 的 `I0/log.jsonl`、`IS/log.jsonl`、`IB/log.jsonl` 和 `gpu_summary.json`；均值由第 100、4000 步累计耗时重算。
- 轨迹 WebDataset 是后续独立版本：先验证片段、帧/动作对齐、任务权重和留出，再对照 LMDB；不改变现有数据或本版训练路径。
