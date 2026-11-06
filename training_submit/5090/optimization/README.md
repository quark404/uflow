# V0 优化结论

## 当前选择

正式训练使用 `--optimized --full-nodes 1/4`：**micro4 / accum8、workers4 / prefetch4**，
开启 `mixed_defer_metrics` 和 `trajectory_image_read_mode=batched`。
继承 compile、worker tokenize、文本合批、32 ranks ×16 I/O 准备。
数据、固定留出及学习率见[训练入口说明](../README.md)。
四卡等 batch 短测使用 micro4/accum4；正式版不限制总 batch64。

## 已完成的证据

全量十源 VQA/caption + ABC-130K，四卡 micro2/accum8/batch64，
统一取第 101–500 步的跨 rank 最大步时；验证/保存不计入单步。

| 版本 | 平均秒/步 | 中位数 | P95 | GPU利用率约 | 判断 |
|---|---:|---:|---:|---:|---|
| 本批 baseline | 1.4474 | 1.3991 | 1.5129 | 61.6% | 同批对照 |
| 延后指标归约 | 1.3942 | 1.3530 | 1.5123 | 61.9% | 选入，步时 -3.67% |
| 轨迹批量读取 | 1.3990 | 1.3582 | 1.4666 | 61.6% | 选入，步时 -3.35% |
| 视觉合批 | 1.4382 | 1.3847 | 1.4886 | 61.3% | 收益不足，不选 |
| prefetch8 | 1.4476 | 1.4082 | 1.5196 | 61.0% | 不选 |
| pin + copy stream | 1.4499 | 1.4141 | 1.4676 | 61.5% | 不选 |
| workers8 + prefetch8 | 1.4512 | 1.4001 | 1.5032 | 62.6% | 不选 |
| EMA参数缓存 | 1.4526 | 1.4125 | 1.5354 | 60.8% | 不选 |
| CPU任务预构造 | 1.4896 | 1.4512 | 1.5318 | 61.0% | 不选 |
| pin + non_blocking | 1.4932 | 1.4500 | 1.5443 | 61.8% | 不选 |
| workers8 | 1.5249 | 1.4039 | 1.5614 | 62.7% | 不选 |

12 项（含诊断）均完成 500 步、250/500 两轮固定留出验证和 checkpoint 保存，
指标有限，留出指纹一致。改变 worker 会改变随机流，不保证逐步样本相同。
节点、存储和并发负载未严格隔离，单次收益不能相加；组合收益仍需实测。
原始日志、精确统计、完整配置及任务 ID 在
`.output/training_reports/v0_ablations_20261106/analysis.json`；
冻结提交在 `.output/cluster_submit/v0_ablations_20261106T143538Z/`。

历史读取验收 `bcloud-bj-zone1-33b0fe63aac1`：
500 步、两轮验证和保存成功；稳态 **1.355 秒/步、47.25 样本/秒、GPU约62.6%**。
准备188秒，trainer全程1092秒；验证合计45.7秒，保存25.3秒。
它比本批 baseline 更快，说明环境波动大于部分优化收益，不能跨任务作严格因果比较。
更早无索引版1.502秒/步、逐rank索引读取版1.465秒/步，仅作历史参考。
证据分别保留在 `.output/training_reports/` 原目录。

## 长尾与正确性边界

- 诊断确认过 GC 暂停3.44/5.58秒，但本批 baseline 慢步额外时间仅约2.5%；
  不能解释全部GPU空闲，也不能外推40k步发生频率。
- 不默认启用GC freeze：恢复生命周期和等价性未验收。
- 全量bucket索引采用顺序读取后内存查询，任务索引rank0读入再广播；
  不暂存输入、不重建索引。桶图片I/O仍可能抖动。
- 本地 micro4/accum4 正常停止于2062步；保留最终权重与日志，
  清理中间500/1000/1500/2000权重和20步短测权重，不再保留重复测试大文件。
- 本地组合 micro8/accum2 第1步后OOM，不作为可用配置。
- micro4/accum8、多节点长期稳定性、warmup之后数值、checkpoint恢复和
  TensorBoard页面仍需真实运行验收。流式worker游标未保存，不保证精确续训。
- 500步验收中梯度范数持续超过裁剪阈值；有限loss不代表长期稳定。
  validation是flow loss，不是官方VQA准确率或机器人成功率。

## 组合复验与回退

两项收益开关组合的四卡500步任务：
`bcloud-bj-zone1-0cdbcbc47b42`（micro2/accum8）、
`bcloud-bj-zone1-982cf4863f49`（micro4/accum4）。
回执在 `.output/cluster_submit/v0_combined_20261106T163514Z/`；
提交不代表已完成，需按同一101–500步窗口比较。

去掉 `--optimized` 回到micro2/accum8、普通指标归约和parallel轨迹读取。
`--ablation`保留单项复现入口，不额外复制测试配置。
轨迹WebDataset留作独立后续版本，不混入当前基线。
