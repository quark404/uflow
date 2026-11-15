# 廊坊与 AIDC：V0 40k 训练速度差异

核查时间：2026-11-09 08:57–09:06 UTC。只读查询历史任务与线上 Grafana；没有停止、重启或修改训练，也未修改 evaluation。

## 结论

**最强证据指向 bucket 的缓存读取路径差异，而不是训练配方不同或 GPU 降频。**
廊坊全程累计 2.895 秒/步，AIDC 1.705 秒/步；廊坊慢 69.8%，完成同样 40k 步多用约 13.34 小时。
现有证据不能把全部差值精确分摊给 I/O、CPU 和 DDP；历史任务没有开启分阶段 profiler。

## 对照身份与训练时间

| 项目 | 廊坊 | AIDC |
|---|---|---|
| job | `acloud-langfang-444fae8c49c8` | `aidc01-533c2bf5a824` |
| 物理节点 | `ali3gpu-5090-037.hogpu.cc` | `aidc01-gpu-5090-296.hogpu.cc` |
| GPU / micro / accum / batch | 8 × 5090 / 4 / 8 / 256 | 相同 |
| loader workers / prefetch | 4 / 4 | 相同 |
| 结果 | 40,000 步，Succeeded | 40,000 步，Succeeded |

两份实际 config 只有 run_name 不同；上传快照的全部 70 个 juice Python 文件逐文件 SHA256 相同，镜像名称相同。
40k 步逐步比较，所有来源/任务样本数及 V/L/A active 数量均一致；这不等于验证了每条样本身份完全一致。
两边 compile、五种轨迹任务、全量 V0 来源、每 1k validation / 5k checkpoint 设置相同。

| optimizer step 窗口 | 廊坊平均秒/步 | AIDC平均秒/步 |
|---|---:|---:|
| 1,001–5,000（4,000 条） | 3.445 | 1.803 |
| 10,001–20,000（10,000 条） | 3.100 | 1.718 |
| 30,001–40,000（10,000 条） | 2.338 | 1.630 |
| 39,001–40,000（1,000 条） | 2.508 | 1.652 |

窗口表使用 last_step_seconds：各 rank 的单步最大值，包含取 batch、编码、前反向和更新，不包含步后的 validation/checkpoint。
全程累计值使用最后一条 sec_per_step：扣除 validation，但包含 checkpoint/日志等开销，不能与窗口均值混为一种口径。
result.json 总耗时分别为 32.438 / 19.097 小时；validation 总耗时仅 248.86 / 238.55 秒，不能解释 13 小时差距。

## 线上资源与 bucket 证据

采集实际任务所属节点的历史时序，而非拿当前队列繁忙程度解释过去任务。
统一过滤启动后前 30 分钟和结束前 2 分钟，60 秒采样，rate 使用 2 分钟窗口。
CPU 是容器指标；GPU 按该 job 的 pod 精确筛选，避免混入前后任务；存储是节点/卷级指标，可能包含同节点其它访问。
延迟表是每分钟「两分钟 duration sum / count」的算术平均，不是单图耗时、P95 或全请求加权平均。

| 指标 | 廊坊 | AIDC |
|---|---:|---:|
| GPU 平均利用率 | 79.43% | 74.56% |
| GPU 平均功耗 | 215.9 W | 319.2 W |
| GPU 平均 SM 频率 | 2,883 MHz | 2,853 MHz |
| GPU 显存频率 | 13,801 MHz | 13,801 MHz |
| CPU 配额 / 平均实际使用核数 | 144 / 8.35 | 160 / 9.86 |
| CPU CFS throttled-period 比例 | 0 | 0 |
| robot_lab 远端缓存读取平均延迟 | 13.136 ms | 5.720 ms |
| robot_lab2 远端缓存读取平均延迟 | 1.707 ms | 0.204 ms |
| robot_lab FUSE 整体操作平均延迟 | 12.020 ms | 5.238 ms |
| robot_lab2 FUSE 整体操作平均延迟 | 1.736 ms | 0.251 ms |
| robot_lab 逻辑读取吞吐 | 11.306 MiB/s | 19.219 MiB/s |
| robot_lab 后端对象存储读取吞吐 | 4.508 MiB/s | 0.030 MiB/s |

bucket 元信息确认 robot_lab 为 jfs3、robot_lab2 为 jfs；本机实际挂载对应 aidi-store-data3 / aidi-store-data。
这里是 bucket 的底层 JuiceFS 指标，不表示训练改用 /jfs-public。
五个 VQA 来源与 ABC LMDB 位于 robot_lab2；Cambrian、四个 caption 来源与轨迹语言标注等位于 robot_lab。

## 如何解释与下一步

- **缓存路径是首要嫌疑。** 廊坊两卷远端缓存延迟分别为 AIDC 的 2.30 / 8.37 倍；robot_lab 同时更依赖后端对象读取，支持缓存覆盖或缓存服务路径不同。不能把不同计数器字节数直接换算为精确命中率。
- **不是简单“对象存储服务延迟更大”。** 实际发生后端对象读取时，robot_lab 的平均延迟廊坊约 251 ms、AIDC 306 ms；AIDC 的优势更像少走这条路径，而非每次对象 GET 都更快。
- **没有明显 GPU 降频证据。** 廊坊 SM/显存频率不低，不能把功耗低直接说成限功耗。高利用率、低功耗与等待/通信轮询相容，但缺少 trace，不能直接确认是 NCCL。
- **总 CPU 配额没有用满且无 CFS 限流。** 仍未排除单线程解码、调度及个别 rank 供数不及时；没有 PCIe/P2P 带宽证据，也不能排除通信差异。
- 若只保留历史配方的一个训练位置，现有结果支持优先 AIDC；不是保证所有 AIDC 节点以后都能保持该速度。
- 优先请平台核对上述两个节点在对应任务时段的 jfs3/jfs 缓存服务、命中情况和跨区路径。若再做验证，仅需同一冻结快照的短窗口，记录每 rank 的 data_wait、encode、backward_sync 与 storage get；不必再跑 40k。

证据：`.output/cluster_speed_analysis_20261109/summary.json`（原始输入 SHA256、窗口统计）、同目录 `*_online.json`、`*_bucket_metadata.json`、`*_jfs_*.json`、`*_gpu_pod_clock_temp_power_util.json`。
历史原始训练日志：`.output/training_reports/v0_three_runs_20261109T0225Z/{langfang,aidc}/`。
