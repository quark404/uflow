# 数据加载与离线索引

图文与轨迹共用统一训练引擎，均采用**按需流式读取（On-Demand）**，不将全量媒体常驻内存。数据台账见 [图文数据](../data/vqa/README.md) 与 [轨迹数据](../data/trajectory/README.md)；并发与 I/O 默认参数（`8w/p8/t8`、`TMPDIR` 兜底等）见 [训练指南](train.md)。

## 1. 缓存与一致性契约

- **不重算整文件哈希**：启动时只校验任务规则与选中 episode 的有序身份摘要，不扫描媒体。
- **按源独立构建**：各源索引独立存储，新增数据源无需重建已有索引。
- **变更须手动重建**：源 LMDB、语言标注、任务窗口或过滤规则变更后，必须使用新工作目录重建受影响源的 Catalog 与任务索引。

## 2. 图文域（LMDB 流式）

- **启动与分片**：`mixed_streaming_image_text=true` 时按分片分配给各 rank/worker；每个 worker 必须分到有效样本，否则报错。
- **实时筛选**：离线 LMDB 存原始记录，训练时由 worker 按当前 tokenizer、`128` 文本画布与 `12` QA 答案窗口（含 EOS）实时过滤。仅 `train_datasets` 中列出的来源生效。
- **去重与留出**：配置 `image_text_dedup_index` 后启用跨源去重与验证隔离；未配置时仅保证各库内留出隔离。

## 3. 轨迹域（离线任务索引 + 在线窗口读取）

- **离线任务索引**：优先读取 `overrides.<source>.task_index` 指定的 `tasks*.sqlite`，否则走 `trajectory_task_cache_dir/<source>`。Rank 0 校验后广播，启动时不自动补建。
- **留出与统计**：`overrides.<source>.validation_episodes` 声明单源留出（`[]` 表示全训），运行时取所选源留出并集并从训练窗口剔除。
- **在线读取**：命中窗口后按需读取帧与动作切片；`trajectory_image_read_mode=batched` 复用同一次 LMDB 事务读当前帧与目标帧；单源 HWM LMDB 缓存上限 `64`。

### 单源包（`source.yaml`）与组合配方（`collection.yaml`）

```yaml
# bundles/<source>/source.yaml（相对路径以 source.yaml 所在目录为基准）
schema_version: 1
source: robotwin2_clean_2500
catalog: catalog.sqlite
task_index: tasks.sqlite
validation_episodes: []
representations:
  xyz_stats: xyz.json          # 仅声明时 action/state 均用 EEF8；关闭 state 归一化设 state: null
cameras: [top]
```

```yaml
# collection.yaml（训练配置通过 episode_config 引用）
version: 1
kind: collection
inventory: inventory.json
source_bundles:
  - bundles/robotwin2_clean_2500/source.yaml
```

```bash
# 构建单源包（有留出用 --holdout holdout.yaml 替换 --train-only）
python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 \
  --catalog catalog.sqlite --task-index tasks.sqlite --xyz-stats xyz.json \
  --train-only --output source.yaml

# 组合并离线核验（不读媒体）
python -m scripts.data.trajectory.bundle compose --inventory inventory.json --output collection.yaml source.yaml
python -m scripts.data.trajectory.bundle verify collection.yaml --tasks tasks.yaml
```

### 三视角拼图（`t_mosaic_3view`）

默认布局为 `single_top`；支持在 `source.yaml` 或 `collection.yaml` 的 `overrides.<source>` 中按源声明 `camera_layout: t_mosaic_3view`（单/三视角可混训）：

- **画布规格**：`224×224`，顶部 `top` 占 `224×140`，`left_wrist` / `right_wrist` 各占 `112×84`，直接 Bicubic 铺满；缺相机或空帧直接报错。
- **一致性**：训练与推理共用 `juice/utils/mosaic.py`；Checkpoint 自动记录 `source_camera_layouts`，续训校验、推理按 `unnorm_key` 匹配。

Clean2500 也支持直读 LeRobot v2.1 原始 `Parquet + MP4`（需 `robotwin-raw` 依赖）：

```bash
python -m scripts.data.trajectory.bundle index-raw --raw-root "$RAW" --tasks tasks.yaml --output "$OUT"
python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 --raw-root "$RAW" \
  --camera-layout t_mosaic_3view --train-only --catalog "$OUT/catalog.sqlite" \
  --task-index "$OUT/tasks.sqlite" --xyz-stats "$OUT/xyz.json" --output "$OUT/source.yaml"
```

## 核心代码入口

- 图文流式：`juice/dataloader/vqa/streaming.py`
- 轨迹加载：`juice/dataloader/trajectory/loader.py`
- 任务索引缓存：`juice/dataloader/trajectory/collection_task_cache.py`
- 多域混合调度：`juice/dataloader/mixed.py`