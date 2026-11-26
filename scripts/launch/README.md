# 训练 / 评测速查

从仓库根目录执行。无参数或 `--dry-run` 只预检；`--submit` 才会启动或入队，且仍先预检。

| 脚本 | 用途 |
| --- | --- |
| `train_cluster.sh` | H20 / 5090 集群训练；默认纯全局随机、每卡 8w/p8/t8。 |
| `train_local.sh` | 本地 `torchrun`；仅在确认所选 GPU 空闲后开跑。 |
| `eval_robotwin.sh` | RoboTwin 2.0 全量 10k 闭环评测（1×8）。 |
| `eval_vqa.sh` | 从 Bucket 权重与题单冻结 VQA 评测。 |
| `inspect_job.sh` | 只读查看 AIDI 状态、训练指标和 checkpoint 大小。 |
| `download_ckpt.sh` | 从已结束的 AIDI 作业下载权重与训练元数据到个人 JFS。 |
| `publish_ckpt.sh` | 预检或复制指定 checkpoint 到个人 Bucket 的新版本目录。 |

## 1. 集群训练
```bash
# 廊坊 1×2 H20：Clean2500 单视角 mix-state，关闭 BF16 梯度通信压缩。
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" PLATFORM=h20 QUEUE=project-h20-robot-lab-acloud-langfang NODES=1 GPUS_PER_NODE=2 DDP_BF16_COMPRESS=false CONFIG="$HOME/uflow-operations/clean2500-mixstate-lr-ablation-30k-lf-20261125/peak5e-5/recipe/train.yaml" scripts/launch/train_cluster.sh --submit
# 廊坊 4×8 H20：复用已提交的 60k cosine 图文 + 轨迹混训配方。
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" PLATFORM=h20 QUEUE=project-h20-robot-lab-acloud-langfang NODES=4 GPUS_PER_NODE=8 DDP_BF16_COMPRESS=true CONFIG="$HOME/uflow-operations/uf_1125_c19_noobj_lf_60k_cosine/submission/source/run_recipe/train.yaml" scripts/launch/train_cluster.sh --submit
```

## 2. 本地双卡 200 步短测
```bash
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" GPUS=4,5 CONFIG="$HOME/uflow-operations/clean2500-uf1118-60k-single-top-all2500-30k-local-20261125-r1/recipe/train.yaml" MAX_STEPS=200 EXTRA_OVERRIDES=$'data_preparation_ranks=2\nwarmup_steps=20\nsave_checkpoints=false' scripts/launch/train_local.sh --submit
```

## 3. RoboTwin 2.0 全量 10k
```bash
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/posttrain/clean2500-mixstate-fp32ddp-15k/v1_20261126/checkpoint_015000.pt SEED_CACHE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json EMA_KEY=ema_fast EXTRA_ARGS=--unnorm-key=robotwin2_clean_2500 scripts/launch/eval_robotwin.sh --dry-run
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/posttrain/clean2500-mixstate-fp32ddp-15k/v1_20261126/checkpoint_015000.pt SEED_CACHE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json EMA_KEY=ema_fast EXTRA_ARGS=--unnorm-key=robotwin2_clean_2500 scripts/launch/eval_robotwin.sh --submit
```

## 4. VQA 四项评测
```bash
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/pretrain/uf_1118_234250_32h20/v1_20261123T062847Z/checkpoint_060000.pt BENCHES=vqav2_n1000,gqa,vizwiz,scienceqa_img EXTRA_ARGS=$'--preview-worktree\n--probe-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/probes\n--image-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1' scripts/launch/eval_vqa.sh --dry-run
PYTHON="$HOME/miniconda3/envs/uflow-h20/bin/python" CHECKPOINT=/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-models/pretrain/uf_1118_234250_32h20/v1_20261123T062847Z/checkpoint_060000.pt BENCHES=vqav2_n1000,gqa,vizwiz,scienceqa_img EXTRA_ARGS=$'--probe-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/probes\n--image-root=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1' scripts/launch/eval_vqa.sh --submit
```

- H20、RoboTwin 和 VQA 正式提交需各自的打包范围干净；VQA 的 `--preview-worktree` 仅允许预检。回执保存在 `~/uflow-operations/`。
- 5090 正式提交另需官方提交器要求的 `APSW_WHEEL` 和验证过的镜像；集群作业名由提交器生成。
- RoboTwin 的 prepared cache 含历史 fallback seed，不等同于原始 HWM 固定种子。
- `EXTRA_OVERRIDES` / `EXTRA_ARGS` 环境覆盖时每行一个参数。预检不代表集群配额、镜像或实际运行已验证。

## 5. 查看、下载与发布权重

**集群训练：查作业 → 下到 JFS → 发布到 Bucket。** 可逐条执行（逐条复制时去掉行尾 `&&`），也可整段串行。

```bash
JOB_ID=acloud-langfang-7f7ece16ba90 scripts/launch/inspect_job.sh &&
JOB_ID=acloud-langfang-7f7ece16ba90 CKPT_NAME=checkpoint_015000.pt JFS_DEST_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-downloads/acloud-langfang-7f7ece16ba90 scripts/launch/download_ckpt.sh --submit &&
SRC_RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-downloads/acloud-langfang-7f7ece16ba90 CKPT_NAME=checkpoint_015000.pt RELEASE_NAME=clean2500-mixstate-15k-20261118 scripts/launch/publish_ckpt.sh --submit
```

**本地训练：查目录 → 直接发布，不用下载。**

```bash
RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/clean2500-3view-mixstate-local-15k TAIL_LINES=1 scripts/launch/inspect_job.sh
SRC_RUN_DIR=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/clean2500-3view-mixstate-local-15k CKPT_NAME=checkpoint_010000.pt RELEASE_NAME=clean2500-3view-mixstate-10k-v1 scripts/launch/publish_ckpt.sh --submit
```

查看和下载默认使用 `~/miniconda3/envs/uflow-h20/bin/python`。若 AIDI 有多个输出目录，查看时设 `RUN_DIR`、下载时设 `SRC_RUN_DIR` 为确切的 `/job_data/` 路径。下载与发布省略 `--submit` 或改为 `--dry-run` 都只预检；两者都拒绝覆盖已有目录。
