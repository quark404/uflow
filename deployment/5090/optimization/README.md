# V0 优化结论

## 当前选择

2026-11-09 图文语义基线已恢复为 `language_protocol: pre`：
联合 QA、question-only 条件、12 槽及 PAD-tail 监督，评测用原 16 步 CFG3。
具体契约与验收边界见 [V/L 对齐说明](LANGUAGE_ALIGNMENT.md)。
下列性能数值来自修复前的历史协议，不能当作新协议已测速度或准确率。

正式训练使用 `--optimized --full-nodes 1/4`：**micro4 / accum8、workers4 / prefetch4**，
仅开启 `trajectory_image_read_mode=batched`，`mixed_defer_metrics=false`。
40k正式训练每1000步验证、每5000步保存，保留全部八个里程碑。
继承 compile、worker tokenize、文本合批、32 ranks ×16 I/O 准备。
数据、固定留出及学习率见[训练入口说明](../README.md)。
四卡等 batch 短测使用 micro4/accum4；正式版不限制总 batch64。

## DDP BF16 通信基线

2026-11-09：5090 V0 配方默认开启 `ddp_bf16_compress=true`，后续优化以此为 baseline；
保留显式 `false` 对照，不修改历史冻结配置或重启现有训练。与 JUICE 对标的图文协议不因通信精度改变。
当前顺序短测混有缓存预热，不能把全部速度差归因于压缩。
本地两卡 micro8/accum8/batch128 复验：全量十源图文+ABC、compile及两份EMA不变，
已确认压缩生效；第1步完成，第2步轨迹前向两卡均OOM，进程占用约31.24GiB。
使用expandable分配器，采样未见其他GPU进程；因此正式版仍用micro4，不升micro8。
收据：`.output/bf16_micro8_2gpu_20261109T111548Z/acceptance.json`；未到验证或保存步骤。
它只将梯度通信缓冲转成 BF16、归约后转回原类型；不改变参数、Adam 状态、
QA 编码、loss 或数据读取，FP32 梯度通信字节数减半，但有舍入误差与转换开销。
accum8 仍只在最后一次 backward 同步，不能把通信减半等同于单步快一倍。

提交 `v0_cluster_smoke.py submit --bf16-comparison --directory <新目录> --apsw-wheel <已验证wheel>`：
固定 AIDC 队列、同一组4卡，依次从头跑 FP32/BF16 各500步；
均为 micro4/accum8/batch128、workers4/prefetch4、compile、全量 V0 图文+ABC。
每250步固定留出验证并保存 checkpoint，TensorBoard 按 `_fp32` / `_bf16` 分开。
提交前按入口说明 unset 代理。冻结配置及回执保留在提交目录，不改其他训练任务。
比较101–500步均值/中位数/P95、吞吐、验证loss和GPU监控；
第二版可能受缓存预热影响，小幅差异不直接判为通信收益，500步也不证明长期等价。

## 本地与集群读取差异（2026-11-07）

- **结案：当前本机读取环境问题不再优化，以集群性能为参考；后续集群不开
  LMDB image readahead 实验补丁，正式读取逻辑不变。** 未证明所有本地bucket均慢。
- 对照为2卡、micro4/accum8/batch64、workers4/prefetch4，500步及500步验证，
  不保存checkpoint；151–500步统计。集群原版1.4356秒/步，readahead版1.4800秒/步，
  未见收益；不同节点/缓存未隔离，不能将约3.1%的差值归因于开关。
- 本地readahead版暂测151–447步2.5923秒/步。101–150步数据等待本地/集群为
  0.8057/0.0332秒，worker轨迹LMDB get中位数462/0.1毫秒，解码5.9/4.3毫秒；
  主要差在读取等待，并非GPU计算。采样及缓存不同，不作严格因果比较。
- 两卡已绑定NUMA0，无CPU限流或OOM事件。共享bucket客户端缓存/存储预取为0、
  缓冲100MiB；整机存在I/O压力。客户端并发、缓存及链路贡献未区分，
  不能归咎于5090、跨NUMA或单纯网络延迟；正式四卡及共享挂载均未修改。
- 集群原版任务：`bcloud-bj-zone1-4709713883fd`；readahead任务：
  `bcloud-bj-zone1-1951e0367a4b`。本地临时日志已清理，结论保留在本节；集群冻结记录：
  `.output/cluster_submit/v0_readahead_m4a8_20261107T073540Z/`。
- 临时诊断脚本已归档至`.output/local_bucket_diagnostics_20261107_cleanup/source/`，
  测试进程已退出，工作树不再保留readahead运行时补丁。历史输出及冻结源码保持原路径。

## 已完成的证据

全量十源 VQA/caption + ABC-130K，四卡 micro2/accum8/batch64，
统一取第 101–500 步的跨 rank 最大步时；验证/保存不计入单步。

| 版本 | 平均秒/步 | 中位数 | P95 | GPU利用率约 | 判断 |
|---|---:|---:|---:|---:|---|
| 本批 baseline | 1.4474 | 1.3991 | 1.5129 | 61.6% | 同批对照 |
| 延后指标归约 | 1.3942 | 1.3530 | 1.5123 | 61.9% | 单项曾快3.67%，组合无额外收益，当前关闭 |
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
节点、存储和并发负载未严格隔离，单次收益不能相加；组合实测见下方。
逐任务临时日志已清理，统计汇总及任务 ID 保留在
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
- 本地 micro4/accum4 正常停止于2062步；历史短测权重误删情况见
  `.output/CLEANUP_20261109.md`，尚未恢复；后续清理保留所有现存权重。
- 本地组合 micro8/accum2 第1步后OOM，不作为可用配置。
- micro4/accum8、多节点长期稳定性、warmup之后数值、checkpoint恢复和
  TensorBoard页面仍需真实运行验收。流式worker游标未保存，不保证精确续训。
- 500步验收中梯度范数持续超过裁剪阈值；有限loss不代表长期稳定。
  validation是flow loss，不是官方VQA准确率或机器人成功率。

## 组合复验与回退

2026-11-07 已确认两项开关组合的四卡任务均成功完成500步、250/500验证及保存。
仍以101–500步跨rank最大步时比较，全部batch64：

| 组合版本 | 平均秒/步 | 中位数 | P95 | 样本/秒 | GPU利用率估计 |
|---|---:|---:|---:|---:|---:|
| micro2 / accum8 | 1.4258 | 1.3480 | 1.6641 | 44.89 | 约62% |
| micro4 / accum4 | 0.8479 | 0.8130 | 0.8277 | 75.48 | 约77% |

micro2组合相对baseline平均步时仅下降1.49%，比两个单项的平均结果更慢，
虽然中位数下降3.65%；P95及最大慢步变差，不能认定收益相加或两个开关相互冲突。
micro4组合相对micro2组合步时下降40.53%，吞吐约1.68倍；
主要变化是micro增大、accum减半，没有micro4无开关对照，不能将收益归因于开关叠加。
GPU利用率按日志elapsed对齐监控时间并排除验证/保存估计，非严格时钟同步。
这是batch64短测，不能直接外推正式micro4/accum8的batch128速度。

任务分别为 `bcloud-bj-zone1-0cdbcbc47b42`、`bcloud-bj-zone1-982cf4863f49`；
原始指标及数值输入哈希在 `.output/training_reports/v0_combined_20261107/analysis.json`，
回执在 `.output/cluster_submit/v0_combined_20261106T163514Z/`。

去掉 `--optimized` 使用micro2/accum8、普通指标归约和batched轨迹读取。
当前测试入口移除metrics/combined实验选项；旧结果与冻结源码保持不变。
轨迹WebDataset留作独立后续版本，不混入当前基线。
