# 数据加载与并发标准

图文与轨迹采用**按需流式读取（On-Demand）**，不将全量媒体常驻内存。

## 1. 锁版加载（`VerifiedRecipe`）

- **单一入口**：`train.py` 读取 `recipe.lock.yaml` 生成 `VerifiedRecipe` 并透传给引擎与 DataLoader，启动时**零次整库 Catalog 反序列化**。
- **训练与验证**：Rank 0 首次加载各源 `train/tasks.sqlite` 并校验完整性后广播；worker 按 PID 懒打开只读 SQLite 与 LMDB。正式验证直接消费锁内冻结的 `val` 窗口与图文题单，不重选 holdout。

## 2. 图文域与轨迹域

- **图文（LMDB 流式）**：按分片分配给各 rank/worker，实时按 tokenizer、`128` 文本画布与 `12` QA 答案窗过滤；配置 `image_text_dedup_index` 时启用跨源去重，未配置时仅保证单库内留出隔离。
- **轨迹（在线窗口）**：默认 `single_top`；`trajectory_image_read_mode=batched` 在单次 LMDB 事务内读取当前帧与目标帧（单源 LMDB LRU 上限 `64`）。窗口构造时按锚点四元数自动做符号连续化；`TrajectoryTaskDataset` 预留可选 `condition.camera` sidecar 接口（默认关闭）。

## 3. DataLoader 并发标准（H20 生产默认）

```yaml
num_workers: 8
prefetch: 8
trajectory_io_threads: 12
trajectory_persistent_workers: true
trajectory_worker_sharing_strategy: file_system
mixed_pin_memory: true
mixed_non_blocking: true
mixed_copy_stream: true
gc_after_first_step: collect
```

- **保序并发与异步 H2D**：worker 主线程按 RNG 抽样，`trajectory_io_threads` 线程池并发解码并按原顺序交付（排障可设为 `0`）；配合锁页内存、独立 copy stream 与首步 `gc.collect()` 消除长尾。
- **自动兜底**：`TMPDIR` 超 48 字节或不可写时自动切至 `/tmp/u_<uid>`（防 shm socket 越界）；启动自动将 FD 软上限提至 `65536`。

## 核心代码入口

`juice/dataloader/verified_recipe.py` · `juice/dataloader/mixed.py` · `juice/dataloader/trajectory/loader.py` · `juice/dataloader/vqa/streaming.py`