# 配方编译与锁文件流水线

数据发布、配方编译与训练提交彼此解耦。所有产物写入全新 Bucket 目录，绝不覆盖已有版本；只有显式提交才会申请 GPU。

## 1. 单源建索引（`index_publication`）

新源通过 `PUBLISH → CHECK_SOURCES` 后，立即构建一次不可变索引分片（`train/tasks.sqlite`、`val/tasks.sqlite` 与 `index_receipt.json`）：

```bash
python -m scripts.data.trajectory.index_publication \
  --recipe recipe.yaml --source "$SOURCE" \
  --output "$STAGING" --publish-to "$INDEX_BUCKET/$SOURCE-v1"
```

## 2. 编译锁文件（`compile_recipe`）

离线完成跨源 `(pack, uuid)` 去重归属、train/val 零交叉校验、`single_top` 视角门禁、按去重后轨迹数 `sqrt` 重算权重，并冻结正式验证窗与图文成员，产出 `recipe.lock.yaml`（schema 2）：

```bash
python -m scripts.train.compile_recipe \
  --recipe recipe.yaml --source-indexes source-indexes.yaml \
  --output "$COMPILE_STAGING" --publish-to "$INDEX_BUCKET/$RECIPE-v1"
```

- 未发生跨源重叠的源直接复用原索引分片，仅对受影响源做离线投影重排。
- 图文注册表通过 `repo://` 与内容摘要绑定，可与轨迹索引独立重冻结。

## 3. 从锁文件直接提交（`train_recipe submit`）

编译并发布 `recipe.lock.yaml` 后，在干净的 Git 工作区按[统一提交命令](../scripts/launch/README.md#1-集群训练)直接提交。提交入口只做锁文件、Profile、全局 Batch 与 Git 的轻量校验，然后基于当前 `HEAD` 打快照，经 `aidi_common.py` 提交；不取真实训练 batch、不扫描 Catalog 或 LMDB、不补建索引。`submit --dry-run` 可选，仅检查并打印计划，不提交作业。
