# 数据加载优化

整理：**2026-11-03**。启动准备和训练随机取样分别计时；模型计算与显存结论见 [训练性能](TRAINING_PERFORMANCE.md)。

## 结论

**启动阶段通过 CPU/Gloo 分工、LMDB 批量事务、有界 I/O 和元数据预读消除重复扫描；训练阶段通过动作窗口读取、紧凑采样器和提前双域预取减少随机读取等待。** 不改 bucket 原数据、不强制转 tar、不保存训练筛选索引或展开任务文件。

ABC 全 train 在单机 **32 CPU 协作进程×16 I/O** 下准备 **6 分 35 秒**，端到端 **6 分 55 秒**；本地四卡复用 **4 rank×16 I/O** 的 D04 全量准备仍需 **32 分 19 秒**。两者不是同一运行范围，不能将“约 7 分钟”当成四卡/四节点启动保证。

## 前后性能

| 测量范围 | 优化前 | 最终结果 | 边界 |
|---|---:|---:|---|
| 固定 4,096 条 ABC，32×4，热缓存 | 11.40 秒 | **6.93 秒** | 同范围实现对照，非全量 |
| ABC 106,165 train，数据准备 | 32×4：8 分 49 秒 | **32×16：6 分 35 秒** | 生产 `TrajectoryStream`；计数一致 |
| ABC 全量 CPU 端到端 | 9 分 09 秒 | **6 分 55 秒** | 含进程启动/汇合，不含 VQA、全图解码与 GPU |
| 九源单图 VQA 全量准备 | 无同口径基线 | **328.83 秒** | 16 CPU 进程×4 I/O；含首 batch 验证共 340.79 秒 |
| 全量 D04 四卡完整训练循环 | 约 11.79 秒/步 | **2.547 秒/步** | 全池抽样 100 步；准备另耗 32 分 19 秒 |

历史全量普查约 **1 小时**，但使用不同脚本与额外统计；现在生产准备约 7 分钟，**不能称为严格同条件 8 倍加速**。全量对照共享缓存未受控，也不将各阶段加速比相乘。

ABC 用 **2,227,072 个紧凑块**表示 **2,053,865,387 个窗口**，不落盘数十亿样本。九源 VQA 为 **3,242,376 候选 QA → 2,750,090 有效 QA**、1,081,219 图片组；仅验证每源首 batch 读图，不代表解码所有图片或通过 GPU 训练。

## 技术路线

| 阶段 | 方法 | 解决的问题 |
|---|---|---|
| 启动分工 | CUDA/模型初始化前 CPU/Gloo 分配候选，汇合计数与语言签名 | 避免各 rank 重复全量扫描，保留失败传播 |
| 合并读取 | 复用只读事务，动作/时间戳排序 `getmulti` 后还原顺序；合读相邻动作字段 | 减少逐 key 小事务和重复访问，检查不变 |
| 有界并发 | 线程池、按轨迹长度分块、仅 ABC 元数据 readahead；VQA 同样预取元数据 | 覆盖 I/O 延迟、减少尾部等待，不全量预读图片 |
| 紧凑表示 | 在内存保存 episode/规则/锚点区间，数组化采样器 | 避免样本展开和大量 Python 对象，保持权重与顺序 |
| 训练按需读 | `EpisodeWindow` 读取 ABC H16 所需原生分片，无动作任务跳过动作读取 | 避免随机采样时反复读整轨迹；其他来源保留完整读取回退 |
| 流水线重叠 | 模型初始化前同时启动两域 DataLoader，统一回收 worker | 首步等待 18.54→0.069 秒，后续预取覆盖远端延迟 |

**检查不为速度让步**：每次训练启动重新过滤，随后按需读图，不在每 batch 重扫；动作对齐、HWM affine、32D padding、有效维 mask 和英文段边界保留。已有 source catalog 可复用，但不新建持久训练筛选索引。合读相邻字段尚未证明全量启动提速，预取前移也不等于删除启动成本。

## 并发参数怎么使用

| 场景 | 启动准备 | 训练取样 |
|---|---|---|
| 单机 ABC CPU 基准 | 32 协作进程×16 I/O | 不训练 |
| 本地四卡已验收配置 | 4 DDP rank×16 I/O | 每域每 rank workers8 / prefetch4 |
| 4×8 H20 集群映射 | 32 DDP rank×16 I/O，每节点 8×16 线程 | 以实际冻结配置为准，不能照搬本地 worker 数 |

rank 是进程，不是 CPU 核；准备 I/O 线程不是 DataLoader worker。准备完成回收线程/句柄，各 rank 仍持完整紧凑池，不能声称 RAM 除以 rank 数。四卡双域 workers8 合计 **64 个 worker**；扩大至 32 卡需另验 CPU/RAM 与存储负载。通用准备线程默认 4，选定配方显式设 16。

## 后续与证据

优先验证获准新集群任务的真实启动与吞吐，再优化全量准备、任务池内存和数据扩容；不修改已提交源码快照，不用单机热缓存结果承诺四节点性能。新数据接入流程见 [data/README.md](data/README.md)。

- CPU 全量及并发选型：JFS `uflow-data/development/outputs/data-check/loading-io-20261029/summary.json`。
- 九源单图全量验证：`data/processing_info.json → derived_collections.bucket_dataset_lmdb_v1.single_image_full_load`。
- GPU 全量最终：JFS `uflow-training/targeted_loading_retry_20261030_1510/attempt_01/summary.json`；实现对照在 `targeted_loading_20261030/`。

实现集中在 `juice/data/preparation.py`、`juice/data/trajectories/` 和 `juice/train/{mixed_data,trajectory_data}.py`；回归入口为 `tests/test_data_preparation.py`、`tests/test_trajectory_catalog.py`、`tests/test_trajectory_full.py`、`tests/test_cluster_mixed.py`。数据规模与七任务分项见 [README](README.md#轨迹数据)，不在本页另维护数据台账。
