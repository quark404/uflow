# 训练 / 评测速查

从仓库根目录执行，每次正式运行使用新的实验名。锁版训练使用 `train_recipe submit`；下表的 Shell 包装脚本使用各自的 `--dry-run` / `--submit`。

| 脚本 | 用途 |
| --- | --- |
| `train_cluster.sh` | 兼容直接传入训练 YAML 的 H20 / 5090 旧入口；锁版集群训练见下方。 |
| `train_local.sh` | 本地 `torchrun`；仅在确认所选 GPU 空闲后开跑。 |
| `eval_robotwin.sh` | RoboTwin 2.0 全量 10k；固定单节点，可选 `QUEUE` 和 `GPUS_PER_NODE`。 |
| `eval_vqa.sh` | 从 Bucket 权重与题单冻结 VQA 评测；可选 `QUEUE`、`NODES` 和 `GPUS_PER_NODE`。 |
| `inspect_job.sh` | 只读查看 AIDI 状态、训练指标和 checkpoint 大小。 |
| `download_ckpt.sh` | 从已结束的 AIDI 作业下载权重与训练元数据到个人 JFS。 |
| `publish_ckpt.sh` | 预检或复制指定 checkpoint 到个人 Bucket 的新版本目录。 |

## 1. 集群训练

按[配方流水线](../../docs/recipe-pipeline.md)编译并发布 `recipe.lock.yaml`，在干净的 Git 工作区选择 Profile 后直接提交：

```bash
python -B -m scripts.launch.train_recipe submit \
  --recipe "$RECIPE_LOCK" --profile h20-4x8
```

- `h20-4x8` 为廊坊 32 卡，默认 `32 × 64 × 2 = 4096`、`trajectory_checkpoint_every=0`。廊坊双卡 `lfh20-2g` 复用同一锁时，显式传 `--max-steps 300 --set run_name=my_benchmark batch_size=256 data_preparation_ranks=2 save_checkpoints=false validation_every=0`。`--set` 仅接受运行时白名单参数；数据、训练划分、归一化和学习率计划仍由锁固定，`validation_every=0` 只跳过验证执行。
- 廊坊 32 卡 5090 使用 `lf5090-4x8`，锁内训练配置须符合 [5090 Batch 与显存基线](../../deployment/5090/README.md)。
- 提交只做锁文件、Profile、全局 Batch 与 Git 的轻量校验，再从当前 `HEAD` 打包，经 `aidi_common.py` 提交；不读取真实 batch。加 `--dry-run` 仅打印计划，不提交。
- 离线 FK wheels 默认使用 Profile 的 `fk_wheels`；可用 `--fk-wheels` 指定 wheel 文件或目录，镜像已内置 FK 时可用 `--no-fk-wheels`。

## 2. 本地双卡 200 步短测
```bash
RUN_NAME=clean2500-local-200step PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" GPUS=4,5 CONFIG="$HOME/uflow-operations/clean2500-uf1118-60k-single-top-all2500-30k-local-20261125-r1/recipe/train.yaml" MAX_STEPS=200 EXTRA_OVERRIDES=$'data_preparation_ranks=2\nwarmup_steps=20\nsave_checkpoints=false' scripts/launch/train_local.sh --submit
```

## 3. RoboTwin 2.0 全量 10k
优先用此脚本：默认显式传入下方 Bucket 的冻结 seed + 指令缓存，换缓存只改 `SEED_CACHE`。直接调用底层 `evaluation.simulation submit` 做全量评测时也必须传 `--prepared-seed-cache`；缺失或只有 seed 的文件会在预检报错。预检 JSON 中应看到 `prepared_seed_cache.episodes: 10000` 和集群命令的 `--prepared-seed-cache`。

```bash
RUN_NAME=clean2500-mixstate-15k-robotwin2-10k PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" SOURCE_REF=HEAD QUEUE=project-5090-horizon-labs-aidc GPUS_PER_NODE=8 CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/posttrain/clean2500-mixstate-fp32ddp-15k/v1_20261126/checkpoint_015000.pt SEED_CACHE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json EMA_KEY=ema_fast EXTRA_ARGS=--unnorm-key=robotwin2_clean_2500 scripts/launch/eval_robotwin.sh --dry-run
RUN_NAME=c2500-mixstate-uf1118-60k PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" SOURCE_REF=HEAD QUEUE=project-5090-robot-lab-acloud-langfang GPUS_PER_NODE=8 CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-checkpoints/c2500_mixstate_uf1118_60k_bj_1127_7373c466_ea33_11f1_9b62_00163e492fd8_ckpt060000/checkpoint_060000.pt SEED_CACHE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json EMA_KEY=ema_fast EXTRA_ARGS=--unnorm-key=robotwin2_clean_2500 scripts/launch/eval_robotwin.sh --submit
```

## 4. VQA 四项评测
```bash
RUN_NAME=uf1118-60k-vqa-4bench PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" QUEUE=project-h20-robot-lab-acloud-langfang NODES=1 GPUS_PER_NODE=2 CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/pretrain/uf_1118_234250_32h20/v1_20261123T062847Z/checkpoint_060000.pt BENCHES=vqav2_n1000,gqa,vizwiz,scienceqa_img EXTRA_ARGS=$'--preview-worktree\n--probe-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/probes\n--image-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1' scripts/launch/eval_vqa.sh --dry-run
RUN_NAME=uf1118-60k-vqa-4bench PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" QUEUE=project-h20-robot-lab-acloud-langfang NODES=1 GPUS_PER_NODE=2 CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/pretrain/uf_1118_234250_32h20/v1_20261123T062847Z/checkpoint_060000.pt BENCHES=vqav2_n1000,gqa,vizwiz,scienceqa_img EXTRA_ARGS=$'--probe-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/probes\n--image-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1' scripts/launch/eval_vqa.sh --submit
```

- RoboTwin 的 `SOURCE_REF=HEAD` 只打包已提交源码；不设置则要求打包范围干净。H20/VQA 仍需各自打包范围干净；VQA 的 `--preview-worktree` 仅用于预检。回执在 `~/uflow-operations/`。
- RoboTwin 的 prepared cache 含历史 fallback seed，不等同于原始 HWM 固定种子。
- `EXTRA_OVERRIDES` / `EXTRA_ARGS` 环境覆盖时每行一个参数。预检不代表集群配额、镜像或实际运行已验证。

## 5. 查看、下载与发布权重

**集群训练：查作业 → 下到 JFS → 发布到 Bucket。** 可逐条执行（逐条复制时去掉行尾 `&&`），也可整段串行。

```bash
JOB_ID=acloud-langfang-631e53f21a7c scripts/launch/inspect_job.sh &&
JOB_ID=acloud-langfang-631e53f21a7c CKPT_NAME=checkpoint_030000.pt JFS_DEST_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-downloads/acloud-langfang-631e53f21a7c scripts/launch/download_ckpt.sh --submit &&
SRC_RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/clean2500-uf1118-60k-single-top-all2500-30k-local-20261125-r1 CKPT_NAME=checkpoint_030000.pt RELEASE_NAME=clean2500-uf1118-60k-single-top-all2500-30k-local-20261125-r1 scripts/launch/publish_ckpt.sh --submit
```

**本地训练：查目录 → 直接发布，不用下载。**

```bash
RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/clean2500-3view-mixstate-local-15k TAIL_LINES=1 scripts/launch/inspect_job.sh
SRC_RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/clean2500-3view-mixstate-local-15k CKPT_NAME=checkpoint_010000.pt RELEASE_NAME=clean2500-3view-mixstate-10k-v1 scripts/launch/publish_ckpt.sh --submit
```

查看和下载默认使用 `~/miniconda3/envs/uflow-h20/bin/python`。若 AIDI 有多个输出目录，查看时设 `RUN_DIR`、下载时设 `SRC_RUN_DIR` 为确切的 `/job_data/` 路径。下载与发布省略 `--submit` 或改为 `--dry-run` 都只预检；两者都拒绝覆盖已有目录。
