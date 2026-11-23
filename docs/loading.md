# 数据加载与离线索引机制

图文与轨迹共用统一训练引擎，但数据准备路径各自独立：训练时均采用**按需流式读取（On-Demand）**，不将全量媒体常驻内存。
各数据集的登记路径与规模台账见 [图文数据](../data/vqa/README.md) 与 [轨迹数据](../data/trajectory/README.md)。

## 1. 缓存与一致性契约

为消除大规模分布式启动的 I/O 阻塞，数据加载链路遵循以下全局契约：

- **底层数据保持不可变：** 启动时不重算 Catalog、LMDB 或 task index 的整文件哈希。新版轨迹索引只校验任务规则和选中 episode 的**有序身份摘要**，无需读取媒体。
- **独立构建与增量复用：** 每个来源的索引独立存储；新增数据源时无需重建已有来源的索引，旧名称索引可直接复用。
- **变更须手动重建：**
  - 源 LMDB、语言标注或扫描配置变更时，必须使用**新的扫描工作目录**重新构建 Catalog 与任务索引（扫描续跑仅按路径跳过已完成包，不自动检测内容变更）。
  - 修改任务窗口或数据过滤规则后，必须手动为受影响的数据集重建离线索引。
  - *注意：身份一致不代表媒体完好，数据入库前仍须执行离线验收（见 `.agent/instructions/data.md`）。*

## 2. 图文域：LMDB 流式读取

```text
来源登记 ──▶ LMDB 分片清单 ──▶ Rank / Worker 分配分片
                                  │
微批次（Microbatch）◀── 实时 Tokenizer 过滤 ◀── 按来源权重采样流
```

- **启动与 Worker 分配：** 启用 `mixed_streaming_image_text=true` 时，启动阶段仅初始化分片列表、采样权重与固定留出集身份。每个 worker 必须分到包含有效样本的分片，否则会触发运行时失败（不可用“整库有数据”替代 worker 覆盖度检查）。
- **完整入库、实时筛选：** 离线 LMDB 保留完整原始图文记录；训练时由 worker 实时加载图像，并按当前 tokenizer、`128` 文本画布长度及 `12` QA 答案窗口（含 EOS）动态筛选。
- **监督与来源激活：** VQA 保留独立问答监督，Caption 按 `task_mixture` 比例选择生成方向；仅配置于 `train_datasets` 的来源才会生效。
- **去重与跨源留出隔离（`image_text_dedup_index`）：**
  - 配置匹配当前选源的去重索引后，系统按实际数据目录核对选源，实现跨来源去重与验证集内容隔离。
  - 未配置去重索引时，仅能保证固定留出图像在各自配置的 LMDB 目录内被排除，无法阻止跨库重复图像泄漏（实验报告中须注明此局限）。

## 3. 轨迹域：离线任务索引 ＋ 在线窗口读取

```text
[离线] 来源 Catalog + 动作/语言检查 + 任务规则 ──▶ 紧凑任务索引（Task Index）
[在线] 复用索引 ──▶ 按任务权重采样 ──▶ 定位 Episode/窗口 ──▶ 按需读取动作与图像
```

- **离线任务索引：**
  - Collection 优先读取 `overrides.<source>.task_index` 指定的绝对 `tasks*.sqlite` 文件，未指定的源走 `trajectory_task_cache_dir/<source>`。全部源各自指定时可以省略全局根目录；也可以混用两种路径。
  - Rank 0 内存读取并校验索引，再通过 CPU 准备进程组广播。配置持久索引后启动不补建；新版写入规则和有序 `(source, pack, key, uuid, length)` 摘要，不匹配直接报错。缺少这些字段的历史索引仍按旧格式读取，并记录 `trajectory_task_index_legacy`。
  - 若任务定义、tokenizer、动作表示或归一化契约发生不兼容变更，须重新生成匹配索引。
- **单源固定留出与统计：**
  - `overrides.<source>.validation_episodes` 独立声明该源 `{source, episode_id}` 列表，`episode_number` 只是可选位置提示，`[]` 表示该源全训。需使用 EEF8 拟合统计时，在 `representations.xyz_stats` 设 `validation_scope: source`，声明拟合实际排除的本源身份；它必须与留出声明一致。
  - 新模式取所选源留出并集，不另按 `validation_trajectory_episodes` 抽样。运行时从训练窗口中移除全部留出 episode，`validation_split.json` 结构不变。旧配方全局内嵌清单仍按原全局计数、seed 和匹配规则验证。
- **合并 Catalog 查询（`merged_catalog`）：** 可选。指定时来源筛选、包别名解析和留出身份回查复用合并库；否则直接使用各源独立 Catalog。
- **单源资产包（`source.yaml`）：** 新配方可只列资产包路径。`inventory` 仍提供原始数据路径模式和机器人适配信息，不再承载任务索引、归一化统计或留出。旧配方仍可使用 `catalog_root` / `overrides`；混合选源时用 `sources` 显式列出顺序，`overrides` 可补充包未声明的字段，不可覆盖包已固定的字段。
- **在线读取与缓存特性：**
  - 命中窗口后仅按需读取当前样本所需帧与动作切片（注：未分片的 LMDB 数组仍需整块读出后再切片），并在进入模型前完成动作/state 转换与固定归一化（见 [动作契约](actions.md)）。
  - **批读事务优化：** `trajectory_image_read_mode=batched` 模式下，当前帧与目标帧共用同一次图像 LMDB 事务（兼容 ABC 与 HWM 多来源），在不改变返回顺序与语义的前提下降低 I/O 次数。
  - **资源上限评估：** 训练 worker 不按来源淘汰轨迹读取器，图文 worker 不限制已打开的 LMDB 数量；轨迹每个 HWM 来源的 LMDB 缓存上限为 `64`，大规模混训前需评估文件句柄（`ulimit -n`）与内存开销。

### 单源包与组合配方

```yaml
# bundles/robotwin2_clean_2500/source.yaml
schema_version: 1
source: robotwin2_clean_2500
catalog: catalog.sqlite
task_index: tasks.sqlite
validation_episodes: []
representations:
  xyz_stats: xyz.json
cameras: [top]
```

包内相对路径以 `source.yaml` 所在目录为基准，绝对路径保持原样；相对引用的文件可随目录一起移动，不会改写 Catalog 内已记录的 LMDB 路径。`validation_episodes` 也可指向含本源身份列表的 JSON/YAML 文件；`xyz.json` 是单源 EEF8 拟合统计对象。仅声明 `xyz_stats` 时默认 action/state 都使用 EEF8；需要关闭 state 归一化可声明 `state: null`。`cameras` 声明资产可用视角，不决定模型输入布局；实际相机键来自每局 LMDB `camera_mapping`。

```yaml
# collection.yaml
version: 1
kind: collection
inventory: inventory.json
source_bundles:
  - bundles/robotwin2_clean_2500/source.yaml
```

`source_bundles` 也支持 `{源名: 包路径}`；路径相对 `collection.yaml`。训练任务配置用 `episode_config: collection.yaml` 引用组合。

```bash
python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 --catalog catalog.sqlite \
  --task-index tasks.sqlite --xyz-stats xyz.json --train-only --output source.yaml
python -m scripts.data.trajectory.bundle compose --inventory inventory.json --output collection.yaml source.yaml
python -m scripts.data.trajectory.bundle verify collection.yaml --tasks tasks.yaml
```

有留出时用 `--holdout holdout.yaml` 替代 `--train-only`。`build` 和 `compose` 只创建新的 `--output`；`verify` 既接受单包也接受组合，不写文件、不读媒体，按训练规则核对留出身份并统计移除的窗口。组合验证直接读取单源 Catalog，不以可选的 `merged_catalog` 为依据。新索引校验身份摘要；旧索引会显示 `legacy_lengths_only`（兼容读取，仅验证位置/长度，不证明等长顺序），未记录规则的索引显示 `not_recorded`。

若历史索引是对旧组合去重后的视图生成的，`build --from-collection <旧组合.yaml>` 可将该源的整包排除范围固化为 `excluded_packs`。生成后不再依赖旧组合；不会修改 Catalog 或索引。若旧组合只移除了某个包的部分轨迹，命令拒绝推断，须提供独立索引。

### 轨迹三视角

默认 `single_top`，沿用原主相机预处理。推荐在 `source.yaml` 或
`collection.yaml` 的 `overrides.<source>` 按源声明布局；`tasks.yaml` 可保留
`cameras: [top]` 作为未声明源的默认值，单视角与三视角源可以混训。可选的 `cameras`
声明记录源内可读相机；拼图顺序始终如下：

```yaml
camera_layout: t_mosaic_3view
cameras: [top, left_wrist, right_wrist]
```

布局要求 `224×224` SigLIP2。顶部 `224×140`，左右腕各 `112×84`；原始 RGB
分别用双三次插值铺满槽位，缺相机或空帧直接报错。当前帧与目标帧分别拼成一张图，
只有轨迹训练才在拼图后应用同样本共享参数的 ColorJitter。旧单视角的预处理和双帧
批读不变。Checkpoint 保存 `source_camera_layouts` 和默认布局；续训检查每源的有效布局，
推理按 `unnorm_key` 选用对应布局。历史 checkpoint 缺省为 `single_top`。

Clean2500 也可直读 LeRobot v2.1 原始 `Parquet + MP4`，无需重转 LMDB。
需要 `robotwin-raw` 额外依赖（PyArrow、PyAV）。以下命令只在新的输出目录写
SQLite、统计 JSON 和清单；离线索引核验三路文件路径，读取 Parquet 建窗口并拟合
训练集 XYZ，不解码视频。Worker 在取样时按精确时间戳解码，视频句柄在进程内限量复用。

```bash
python -m scripts.data.trajectory.bundle index-raw --raw-root "$RAW" --tasks tasks.yaml --output "$OUT"
python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 --raw-root "$RAW" \
  --camera-layout t_mosaic_3view --train-only --catalog "$OUT/catalog.sqlite" \
  --task-index "$OUT/tasks.sqlite" --xyz-stats "$OUT/xyz.json" --output "$OUT/source.yaml"
python -m scripts.data.trajectory.bundle verify "$OUT/source.yaml" --tasks tasks.yaml
```

`index-raw --limit-episodes 10` 仅用于本地冒烟，输出的统计只覆盖该子集。
若仍需三视角 LMDB，可用 `convert_robotwin_clean --camera-layout t_mosaic_3view`，
并用 `bundle build --camera-layout t_mosaic_3view` 声明其布局。

## 4. 并发配置与性能诊断

| 参数层级 | 控制范围与说明 |
| :--- | :--- |
| **准备 Rank / I/O 线程** | 启动期或离线索引构建阶段的 CPU 并行度 |
| **`num_workers`** | 单个 DataLoader 的后台取样子进程数 |
| **`prefetch`** | 单个 worker 预取缓冲的 batch 数量 |
| **`micro` / `accum`** | 单卡单次前向 batch 大小 / 每次参数更新的梯度累计步数 |

- **并发资源评估：** 图文与轨迹拥有各自独立的 DataLoader，验证集评估还可能启动额外 worker，切勿仅按 GPU 数量线性估算 CPU 核数与 `/dev/shm` 共享内存（具体平台基线见 [deployment/5090/](../deployment/5090/README.md) 与 `.agent/instructions/training.md`）。
- **混训 batch 准备：** 默认在 worker 整理轨迹 action/state 和 mask，并省去被编码结果覆盖的视觉、文本占位；性能与回退方式见 [H20 训练优化](../deployment/H20/optimization/README.md)。
- **长尾耗时拆解：** 复用离线索引可大幅缩短启动时间，但无法消除对象存储/Bucket 首次随机读取、图像解码及 worker 队列排队的长尾延迟。性能排查时需分别统计启动、数据等待、存储取值、解码、GPU 计算与验证保存耗时，避免将热缓存重读误判为全训练加速。

## 核心代码入口

- **图文流式读取：** `juice/dataloader/vqa/streaming.py`
- **轨迹加载与读取器：** `juice/dataloader/trajectory/loader.py`
- **逐来源任务索引缓存：** `juice/dataloader/trajectory/collection_task_cache.py`
- **多域混合批次调度：** `juice/dataloader/mixed.py`
