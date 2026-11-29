# Trajectory 与 VQA 数据接入

**全局红线**：历史 Bucket 只读；转换与验收写至新个人目录，获授权后才创建 Bucket 新版本；已登记不等于已入训。所有临时文件必须放在 `/tmp/yaoting.huang-labs/` 下，严禁直写 `/tmp/` 根目录。

## 1. Trajectory：新建物理 LMDB（`physical_pack_split`）

适用于全新原始数据（以 Clean2500 三视角为例）。`splits.json` 与 `policy.json` 规范见 [trajectory-lmdb-publication.md](trajectory-lmdb-publication.md)。

1. **转换与质检**：调用 `action_quality.py` 拦截坏值与步差异常，仅保留合格 episode；对 `train` 单独拟合 `norm_stats.json`（默认 `p1/p99`，旋转不缩放）；原分辨率无损 PNG 按相机分键存储，不离线拼图。

```bash
python -m scripts.data.trajectory.convert_robotwin_clean \
  --source "$RAW" --output "$NEW_JFS_VERSION" --camera-layout t_mosaic_3view \
  --split-manifest splits.json --action-policy policy.json --workers 4
```

2. **发布至 Bucket**：复查视角、帧数、PTS 与统计，复制回读后原子写入 `PUBLISHED.json`。

```bash
python -m scripts.data.trajectory.publish_robotwin_clean \
  --source "$NEW_JFS_VERSION" --destination "$NEW_BUCKET_VERSION" --workers 4
```

3. **建索引与验收**：准备指向 `<publication_root>/packs/<split>/*` 的 `clean-source.yaml`，再建索引并核验（`--train-only` 表示不从已拟合的训练 pack 重划留出，不删物理 `val` pack）。

```bash
python -m scripts.data.trajectory.prepare --config clean-source.yaml --work-dir "$INDEX/scan"
CUDA_VISIBLE_DEVICES='' python -m scripts.train.prepare_trajectory_cache --config "$TRAIN_RECIPE" --cache-dir "$INDEX"
python -m scripts.data.trajectory.bundle build --source robotwin2_clean_2500 \
  --publication-root "$NEW_BUCKET_VERSION" --camera-layout t_mosaic_3view --train-only \
  --catalog "$INDEX/catalog.sqlite" --task-index "$INDEX/tasks.sqlite" --output "$INDEX/source.yaml"
python -m scripts.data.trajectory.bundle verify "$INDEX/source.yaml" --tasks "$TASKS"
CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
  --config "$INDEX/collection.yaml" --sources robotwin2_clean_2500 --samples-per-source 3 --image-size 224
make test-data
```

## 2. Trajectory：历史只读媒体逻辑发布（`logical_episode_split`）

只读引用历史 JPEG/PNG 媒体，不重编码、不复制全量媒体；支持原生 joint 或带固定 URDF/TCP 的 `EEF8`。

1. **QA 与暂存**：全量扫描历史 Catalog，按源冻结物理门限；排查后可通过 `ActionQuality.audit(..., max_bad_fraction=..., minimum_clean_steps=...)` 启用帧级跳窗，生成 `bad_frames.json`（schema 2，区分 `action_bad_frames` / `state_bad_frames` / `all_bad_frames`）。在合格 `train` 的共同干净帧上拟合 `p1/p99` 统计。
2. **预检与发布**：先 `--dry-run` 预检，获授权后去掉 `--dry-run` 发布至 `trajectory_cleaned/<source>/<version>`（发 EEF8 加 `--representation eef8`，经 CPU FK 拟合，四元数不缩放）。媒体回读逐包报告耗时与累计帧键数；`--workers` 控制并发包数（默认 4，最多 16，`1` 为串行）。并发不跳过任何媒体校验。

```bash
python -m scripts.data.trajectory.publish_filtered \
  --staging "$STAGING" --destination "$NEW_BUCKET_VERSION" \
  --media-root "$HISTORICAL_LMDB_ROOT" --image-format jpeg --dry-run
CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
  --source-config "$NEW_BUCKET_VERSION/source.yaml" --samples-per-source 5
```

3. **入配方规则**：任务 YAML 的 `episode_config` 直接指向发布的 `source.yaml`（多源在 `source_bundles` 映射）。已绑定 `norm_stats.json` 的源禁止叠加 `xyz_stats`；禁止从已拟合的 `train` split 再抽 holdout；joint 与 EEF8 不可混用。

**RoboMind2 r8 / Franka Set2**：先用 `python -m scripts.data.trajectory.robomind2_catalog --release-root "$R8_ROOT" --catalog "$CATALOG" --media-roots "$R8_ROOT" "$FRANKA_V2_MEDIA_ROOT"` 导入冻结的行级 profile/split。然后以 `--source robomind2_franka_set2` 运行 `prepare_filtered`，发布时传相同的 `--media-roots`、`--component-targets "$STAGING/component_targets.json"` 和 `--representation eef8`，最后运行 `check_sources`。单个物理包可以混 split 和 profile；不重划官方 split。`top` 取 `front`。动作读取目的行的 puppet 手臂与 master 夹爪，状态始终取 puppet；首行用于状态输入，不进入两组训练统计。

**Clean2500 单视角 EEF8（仅获发布授权后执行）**：先将现有三视角正式 Catalog 的 `val` UUID 导出成 JSON 数组 `$VAL_UUIDS`。复用已有单视角媒体 `robotwin2_clean_2500/v1_20261117T201054` 和同版本历史 Catalog，不用重新转视频；下列 `VERSION` 和 `DEST` 必须是全新版本，不得覆盖三视角发布。验收时还须核对新 `val` 与 `$VAL_UUIDS`，任何 QA 淘汰均应可解释。

```bash
test ! -e "$DEST" && test ! -L "$DEST" || exit 1
python -m scripts.data.trajectory.prepare_filtered --source robotwin2_clean_2500 \
  --catalog "$SINGLE_TOP_CATALOG" --media-roots "$SINGLE_TOP_MEDIA" \
  --holdout-file "$VAL_UUIDS" --staging "$STAGING" --version "$VERSION" --workers 8
python -m scripts.data.trajectory.publish_filtered --staging "$STAGING" \
  --destination "$DEST" --representation eef8 --media-roots "$SINGLE_TOP_MEDIA" --image-format png --workers 8
CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
  --source-config "$DEST/source.yaml" --samples-per-source 5
```

**锁版混训**：`data/trajectory/sources/pretrain_policy.yaml` 排除 `robotwin2_0` 及其变体；仅在配置了已验收的替代发布时补入该源。`single_top` 配方不接受三视角发布，也不在编译时裁剪相机。在编译前用 `scripts.data.trajectory.index_publication` 为替代源建立 train/val 两个分片，再加入 `scripts.train.compile_recipe --source-indexes` 的映射。旧 schema 1 锁需在新目录重编译；不要改写原版本。schema 2 将发布校验、去重、验证窗与图文成员解析前移到编译。训练时按需读取选中行和媒体，并在首次装入训练索引时核对完整 SHA-256。追加式 Bucket 允许硬链接但禁止删除，锁和收据的原子写入会保留隐藏的暂存硬链接（不复制文件内容）。

源级验收仍是发布流程的一部分。编译并发布 `recipe.lock.yaml` 后，按[配方流水线](recipe-pipeline.md)直接执行 `train_recipe submit`，提交时不重跑数据验收或建索引。

## 3. VQA：登记、冻结题单与评测

1. **登记**：在 `data/vqa/datasets.json` 登记只读路径、格式与分区（训练 / `evaluation_only`）；单图、多图、视频分开。
2. **冻结题单（Probe）**：独立目录保存题号、原题/选项、媒体引用与划分信息，审计与训练集的重合范围；只去重媒体存储，不删题。

```bash
python -m evaluation.vqa.core.probes --bench robospatial_home --src "$ROBOSPATIAL_LMDB" --out "$NATIVE_PROBES"
python -m evaluation.vqa.core.probes --bench mmbench --src "$RAW_MMBENCH_EN" --out "$FULL_PROBES" --full
```

3. **接入插件并预检**：在 `evaluation/vqa/benchmarks/` 继承 `BaseBenchmark` 并 `@register_benchmark` 注册；变更评测协议须开新结果目录。

```bash
make test-evaluation
python -m evaluation.vqa.submit --dry-run --queue h20 --nodes 1 --gpus-per-node 2 \
  --run-name "$NEW_EVAL_NAME" --bench robospatial_home,mmbench --checkpoint "$CHECKPOINT" \
  --new-probe-root "$NATIVE_PROBES" --full-probe-root "$FULL_PROBES" \
  --canvas-policy bucket --stage-probes
```
