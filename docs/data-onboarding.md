# 数据接入与发布手册

**操作红线**：历史 Bucket 目录只读，新发布必须写全新版本目录；临时文件统一放 `/tmp/yaoting.huang-labs/`，严禁直写 `/tmp/`。

## 1. Trajectory 接入步骤（`v2_eef8` 逻辑发布）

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
3. **源级验收（`CHECK_SOURCES`）**
   ```bash
   CUDA_VISIBLE_DEVICES='' python -m scripts.data.trajectory.check_sources \
     --source-config "$NEW_BUCKET_VERSION/source.yaml" --samples-per-source 5
   ```
4. **生成单源索引**：参见[配方流水线](recipe-pipeline.md#1-单源建索引index_publication)。
5. **登记台账**：将通过验收的版本追加至 `data/trajectory/releases.yaml`。

编译并发布 `recipe.lock.yaml` 后，直接执行 `train_recipe submit`，提交时不重跑数据验收或建索引。

## 2. 轨迹发布契约与防泄漏门禁

- **两种发布形态**：
  - **逻辑发布（`logical_episode_split`，当前主力）**：只读引用历史媒体（JPEG/PNG），不复制全量图像，仅落盘清洗后的 Catalog、统计与收据。
  - **物理新建（`physical_pack_split`，仅全新原始数据）**：原分辨率无损 PNG 按相机分键存储，禁止有损转码或离线拼图；须通过 `splits.json` 显式拆分 `train` / `val` 物理 pack，通过 `policy.json` 声明通道语义与物理限位（禁止用数据极值冒充）。
- **物理表示与统计口径**：
  - **动作与状态（`EEF8`）**：单臂 8D `[xyz, qwxyz, gripper]`，双臂 16D；单主视角配方强制要求相机布局为 `single_top`（仅 `top`）。
  - **四元数**：磁盘存储统一为 `qw >= 0`；训练构造窗口时由 Loader 按锚点自动做符号连续化，不改写原始发布数据。
  - **归一化（`norm_stats.json`）**：仅在 QA 后的 `train` 干净帧拟合 `p1/p99`，四元数不缩放、不裁剪；`EEF8` 与关节统计严禁混用。
- **发布门禁**：
  - **100% 媒体校验**：`PUBLISH` 必须完成全量帧键回读无缺失后，才允许原子写入 `PUBLISHED.json`；未见 `PUBLISHED.json` 禁止建索引或加载。
  - **零泄漏**：已拟合 `norm_stats.json` 的 `train` split 严禁再抽 holdout；`train` 与 `val` 按 `(pack, uuid)` 严禁交叉。

## 3. VQA 接入

在 `data/vqa/datasets.json`（或独立的仓库内 `repo://` 注册表）登记只读路径、格式与用途分区，单图、多图、视频分开。调整 VQA 选源或权重时独立重新冻结图文计划，无需重跑轨迹索引编译。