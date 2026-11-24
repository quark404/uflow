# Trajectory 与 VQA 数据接入

先确认原始版本、许可、split、已有资产与转换状态。历史 Bucket 只读；转换和验收写到新的个人目录，只有获得发布授权后才创建 Bucket 新版本。已登记不等于已入训：最终由配方显式选源。

**临时目录规范**：严禁直接在 `/tmp/` 根目录下创建临时脚本、日志、测试数据或中间产物；所有临时文件与测试目录必须统一放在 `/tmp/yaoting.huang-labs/` 下（例如 `/tmp/yaoting.huang-labs/uflow/...`），并在验收完成后及时清理。

## Trajectory：无损独立视角 LMDB

1. **冻结源契约。** 在 [`data/trajectory/inventory.json`](../data/trajectory/inventory.json) 登记来源，按源确认相机布局、帧和标签时间对齐、动作与 observed state 的字段/单位/语义，以及整 episode 的 split。按[发布手册](trajectory-lmdb-publication.md)准备 `splits.json` 与 `policy.json`。以下命令以 Clean2500 三视角为例；其他数据源的转换器须接入相同 QA 与发布契约，不能套用 Clean2500 的字段或限位。
2. **转换、质检与拟合。** 转换器先调用 [`action_quality.py`](../scripts/data/trajectory/action_quality.py) 拦截坏数值和物理/步差异常，输出分位数及尾部离群报告，仅把未拒收的 episode 写入 LMDB。`norm_stats.json` 对通过门禁的 `train` 单独拟合 action / state（默认 `p1/p99`，旋转不拉伸）；`val`、`holdout`、`test` 与拒收轨迹均不得参与拟合。每个源视频的解码帧按原分辨率存为无损 PNG，每相机每帧一个 Key；拼图只在读出后执行。

   ```bash
   python -m scripts.data.trajectory.convert_robotwin_clean \
     --source "$RAW" --output "$NEW_JFS_VERSION" --camera-layout t_mosaic_3view \
     --split-manifest splits.json --action-policy policy.json --workers 4
   ```

3. **复核并发布。** 核对 `LMDB_VERSION.json`、根与各 pack 的 `COMPLETED.json`、`qa_report.json`、`norm_stats.json` 与各 pack 的 `index/meta/image` LMDB。经授权后执行下列命令，复查全部必需视角、帧数、PTS 与归一化；文件复制并回读验证后，最后原子写入 `PUBLISHED.json`。

   ```bash
   python -m scripts.data.trajectory.publish_robotwin_clean \
     --source "$NEW_JFS_VERSION" --destination "$NEW_BUCKET_VERSION" --workers 4
   ```

4. **注册 Catalog 并验收。** 先在独立输出目录准备 `clean-source.yaml`（把示例路径替换为实际绝对路径；`splits` 仅列实际发布的 split）：

   ```yaml
   version: 1
   name: robotwin2_clean_2500
   adapter: hwm_lmdb
   primary_camera: top
   camera_layout: t_mosaic_3view
   catalog: /path/to/index/catalog.sqlite
   task_index: /path/to/index/tasks.sqlite
   publication_root: /horizon-bucket/robot_lab/users/<owner>/robotwin2_clean_2500/<version>
   splits:
     train:
       patterns: [/horizon-bucket/robot_lab/users/<owner>/robotwin2_clean_2500/<version>/packs/train/*]
     val:
       patterns: [/horizon-bucket/robot_lab/users/<owner>/robotwin2_clean_2500/<version>/packs/val/*]
   options: {family: robotwin, setting_type: aloha_v2}
   ```

   `"$INDEX"` 是上述索引目录。`"$TRAIN_RECIPE"` 的 `trajectory_config` 指向任务规则 YAML，任务 YAML 的 `episode_config` 指向 `clean-source.yaml`；构建和验收使用同一份 `"$TASKS"` 规则。以下按已发布的原生 joint 统计建索引；若改用 EEF，须另外验证表示、URDF 与对应训练集统计。

   ```bash
   python -m scripts.data.trajectory.prepare --config clean-source.yaml --work-dir "$INDEX/scan"
   CUDA_VISIBLE_DEVICES='' python -m scripts.train.prepare_trajectory_cache \
     --config "$TRAIN_RECIPE" --cache-dir "$INDEX"
   python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 \
     --publication-root "$NEW_BUCKET_VERSION" --camera-layout t_mosaic_3view --train-only \
     --catalog "$INDEX/catalog.sqlite" --task-index "$INDEX/tasks.sqlite" --output "$INDEX/source.yaml"
   python -m scripts.data.trajectory.bundle verify "$INDEX/source.yaml" --tasks "$TASKS"
   python -m scripts.data.trajectory.bundle compose --inventory data/trajectory/inventory.json \
     --output "$INDEX/collection.yaml" "$INDEX/source.yaml"
   CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
     --config "$INDEX/collection.yaml" --sources robotwin2_clean_2500 --samples-per-source 3 --image-size 224
   make test-data
   ```

   `bundle build --train-only` 表示**不再从训练 pack 重划留出**，不删除已物理隔离的 `val` pack。交付 `source.yaml`、`catalog.sqlite`、`tasks.sqlite` 及发布版本的路径。**禁止**有损转码、离线缩边/拼图、训练端静默裁剪、让新版本绕过 `PUBLISHED.json` 入训，或将 Parquet+MP4 直读源混入新 LMDB 配方。历史读取兼容不等于允许发布无收据的新源。

### Trajectory：清洗历史只读媒体，按轨迹逻辑发布

历史原生 JPEG 或 PNG 可以原分辨率、独立相机 Key **只读引用**；不得重新编码、改写源 pack 或复制全量媒体。新建 Clean 转换仍走 `physical_pack_split`（兼容未声明该字段的旧收据），保持无损 PNG 与物理 split 隔离。仅适用于原生 joint action / observed state 的历史逻辑发布走 `logical_episode_split`。

1. 从历史 Catalog 全量扫描有效轨迹，按源冻结物理门限；整条剔除拒收轨迹。暂存 `source.yaml`、只含已通过质检轨迹的 `catalog.sqlite`、`qa_report.json`、`rejected_episodes.json`、`norm_stats.json`。Catalog 的 `episodes.split` 标记 `train` / `val`，可共享历史 pack；QA 记录历史 `holdout_uuids` 及 `holdout_not_in_ready_catalog`，统计记录完整 `fit_episode_ids`，只按合格 `train` 独立拟合 `action` / `state` 的 `p1/p99`。
2. 先用下列命令加 `--dry-run` 做只读预检；获得发布授权后去掉 `--dry-run`。`$NEW_BUCKET_VERSION` 指向新的个人 `trajectory_cleaned/<source>/<version>`。发布只复制并回读校验 metadata，最后独占创建并回读 `PUBLISHED.json`；不依赖 Bucket 支持重命名或删除，绝不覆盖旧版本。

   ```bash
   python -m scripts.data.trajectory.publish_filtered \
     --staging "$STAGING" --destination "$NEW_BUCKET_VERSION" \
     --media-root "$HISTORICAL_LMDB_ROOT" --image-format jpeg --dry-run
   CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
     --source-config "$NEW_BUCKET_VERSION/source.yaml" --samples-per-source 5
   ```

3. 任务 YAML 的 `episode_config` 直接指向发布的 `source.yaml`。它显式标记 `logical_episode_split`、`splits: {train: null, val: null}`（不从路径推断 split）和本版本 `norm_stats.json`；预检核对可读 pack、唯一 UUID、拒收隔离、holdout 归属及 train 与拟合集恒等。不能对该 source 重跑物理 pack 建索引，也不能套用旧任务索引。启用实际训练前，仍应为选定任务规则按 `prepare_trajectory_cache` 流程生成任务窗口索引。
   多源任务可改为引用 collection YAML，在 `source_bundles` 中按源名映射到各自已发布的 `source.yaml`。这些源保留各自的 action/state 统计；collection 不得用 `overrides` 覆盖发布契约，且不能将它们与 EEF 表示或动作转换混用。若配置了 `merged_catalog`，切换源路径后须使用与新路径匹配的合并索引。

## VQA：登记、冻结题单与评测

1. **登记。** 在 [`data/vqa/datasets.json`](../data/vqa/datasets.json) 按逻辑数据集登记只读资产位置、reader/格式与原始 split，明确训练和 `evaluation_only` 分区。已有合规 LMDB 直接引用；新训练数据遵循 [`data/vqa/README.md`](../data/vqa/README.md) 的 LMDB 流程。单图、多图、视频分开，不以截掉媒体来套单图协议。
2. **冻结 probe 与审计重合。** 在独立可写目录保存题号、原题和选项、评分标注、媒体引用、`group_id` / `category`。可用时保存 `media_sha256`、`media_origin`、`source_image_id` 或 `source_image_path`、`source_split` / `original_split`；用它们对照训练源的媒体与划分，记录确证重合和无法判断的范围。编码字节指纹相同能确认重合，不同不能排除转码副本。只去重媒体存储，不因参考答案、题长或重复图片删题；异构子集明确写 `protocol_scope`。

   ```bash
   python -m evaluation.vqa.core.probes --bench robospatial_home \
     --src "$ROBOSPATIAL_LMDB" --out "$NATIVE_PROBES"
   python -m evaluation.vqa.core.probes --bench mmbench \
     --src "$RAW_MMBENCH_EN" --out "$FULL_PROBES" --full
   ```

3. **接入插件并验收。** 在 [`evaluation/vqa/benchmarks/`](../evaluation/vqa/benchmarks/) 继承 `BaseBenchmark`、用 `@register_benchmark` 注册，固定官方题型、Prompt 钩子、计分和分项统计。逐题结果用于配对分析；`eval_identity` 固定题单指纹、Prompt、画布、步数/CFG、RNG/seed、视觉协议和评分版本，`model_identity` 独立记录模型。改变协议应开新结果目录，不能与旧协议混算。

   ```bash
   make test-evaluation
   python -m evaluation.vqa.submit --dry-run --queue h20 --nodes 1 --gpus-per-node 2 \
     --run-name "$NEW_EVAL_NAME" --bench robospatial_home,mmbench --checkpoint "$CHECKPOINT" \
     --new-probe-root "$NATIVE_PROBES" --full-probe-root "$FULL_PROBES" \
     --canvas-policy bucket --stage-probes
   ```

   检查预检的题量、分块、模型资产与挂载；`--dry-run` 不提交作业。历史冻结题单不可覆盖，预检也不可代替真实评测。详见 [VQA 运行手册](../evaluation/vqa/README.md)。
