# EEF8 配方发布与提卡

数据发布、配方编译和提交是三条独立边界。只有显式执行 `submit` 才会申请 GPU；`index_publication`、`compile_recipe`、`preflight` 和 `submit --dry-run` 都不会提交作业。

1. 在 `PUBLISH → CHECK_SOURCES` 通过后，立即为新源构建一次任务索引。以训练配方定义窗口和分词契约：

   ```sh
   python -m scripts.data.trajectory.index_publication \
     --recipe recipe.yaml --source SOURCE --output "$STAGING" \
     --publish-to "$INDEX_BUCKET/SOURCE-v1"
   ```

   产物为独立的 `train/tasks.sqlite`、`val/tasks.sqlite` 和最后写入的 `index_receipt.json`。索引收据固定源版本、Catalog、QA、坏帧、归一化和分词资产；窗口规则变化应生成新分片。发布需授权，已有目录不会被覆盖。

2. 在训练开始前用 `source-indexes.yaml` 将每个已启用的源映射到它的不可变分片目录。配方引用的文件路径相对配方目录解析：

   ```sh
   python -m scripts.train.compile_recipe --recipe recipe.yaml \
     --source-indexes source-indexes.yaml --output "$COMPILE_STAGING" \
     --publish-to "$INDEX_BUCKET/RECIPE-v1"
   ```

   每个 split 内按 collection 配置顺序保留首个 `(pack, uuid)` 所有者。跨 train/val 重叠直接报错；不挪动验证样本，不重新拟合源统计。受影响分片只投影已有索引、重排位置，不重读轨迹媒体。`overlap_ownership.jsonl` 记录每条被移除的别名，训练权重按去重后的 episode 数开平方再归一化。`recipe.lock.yaml` 在 Bucket 回读成功后写入。图文配方若引用仓库的 `data/vqa/datasets.json`，锁文件绑定其内容，运行时从同一代码快照读取而非从 Bucket 相对寻址。历史无收据分片只有显式 `--adopt-legacy-cache` 才能迁移，仍须通过有序 episode、窗口规则及 SQLite 完整性校验。

3. 以提交时要使用的 Git 提交运行真实 CPU 预检：

   ```sh
   python -m scripts.launch.train_recipe preflight \
     --recipe "$INDEX_BUCKET/RECIPE-v1/recipe.lock.yaml" --profile lf5090-4x8
   ```

   预检校验完整 SHA-256，走生产 DataLoader 对逐源样本、已发布 val 和真实混合 batch 检查有限值。`READY.<profile>.json` 绑定锁、Profile、代码提交和文件状态。Profile 不接受配方覆盖集群、拓扑或挂载；新代码、窗口或数据版本应重新验收。CPU 预检不代表 GPU 吞吐、显存或资源可用性已验证。

4. 有卡后，提交只读 `READY` 并校验小文件哈希和大文件状态，不重扫 Catalog、不补建索引。代码从绑定的 Git 提交打快照，走标准 AIDI guard：

   ```sh
   python -m scripts.launch.train_recipe submit \
     --recipe "$INDEX_BUCKET/RECIPE-v1/recipe.lock.yaml" --profile lf5090-4x8
   ```

   加 `--dry-run` 只检查和打印计划；若缺少分片仍会拒绝。5090 的平台镜像与离线 wheel 要求不变；镜像未内置 FK 时传 `--fk-wheels`。启动环境仍按原门禁检查 Bucket、独立输出目录和模型依赖。预编译和 CPU 预检可以提前完成；提交耗时和排队耗时应分开计量。
