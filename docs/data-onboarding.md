# 数据接入操作手册

**操作红线**：历史 Bucket 目录只读，新发布必须写全新版本目录；临时文件统一放 `/tmp/yaoting.huang-labs/`，严禁直写 `/tmp/`。

## 1. Trajectory 接入（`v2_eef8` 逻辑发布）

按顺序执行以下 5 步（数据格式与门禁规范见 [trajectory-lmdb-publication.md](trajectory-lmdb-publication.md)）：

1. **QA 与暂存（`PREPARE`）**
   ```bash
   python -m scripts.data.trajectory.prepare_filtered \
     --source "$SOURCE" --catalog "$CATALOG" --media-roots "$MEDIA_ROOT" \
     --staging "$STAGING" --version "$VERSION" --workers 8
   ```
   特例：RoboMind2 r8 需先跑 `scripts.data.trajectory.robomind2_catalog` 导入行级 split；Clean2500 单视角需加 `--holdout-file "$VAL_UUIDS"` 复用原验证集。

2. **并发发布与媒体校验（`PUBLISH`）**
   ```bash
   python -m scripts.data.trajectory.publish_filtered \
     --staging "$STAGING" --destination "$NEW_BUCKET_VERSION" \
     --media-roots "$MEDIA_ROOT" --representation eef8 \
     --image-format jpeg --workers 16
   ```
3. **源级验收（`CHECK_SOURCES` + `LOADER_PREFLIGHT`）**
   ```bash
   CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
     --source-config "$NEW_BUCKET_VERSION/source.yaml" --samples-per-source 5
   ```
4. **生成单源索引**：参见[配方流水线](recipe-pipeline.md#1-单源建索引index_publication)。
5. **登记台账**：将通过验收的版本追加至 `data/trajectory/releases.yaml`。

源级验收仍是发布流程的一部分。编译并发布 `recipe.lock.yaml` 后，按[配方流水线](recipe-pipeline.md)直接执行 `train_recipe submit`，提交时不重跑数据验收或建索引。

## 2. VQA 接入

在 `data/vqa/datasets.json`（或独立的仓库内 `repo://` 注册表）登记只读路径、格式与用途分区，单图、多图、视频分开。

调整 VQA 选源或权重时独立重新冻结图文计划，无需重跑轨迹索引编译。
