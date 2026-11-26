# 训练 / 评测速查

先激活项目 Python 环境，修改脚本顶部变量或通过环境覆盖。无参数或 `--dry-run` 只预检；`--submit` 才会启动或入队，且仍先预检。

| 脚本 | 用途 |
| --- | --- |
| `train_cluster.sh` | H20 / 5090 集群训练；指定 `CONFIG`，默认纯全局随机、每卡 8w/p8/t8。 |
| `train_local.sh` | 本地 `torchrun`；指定 `CONFIG` 与已确认空闲的 `GPUS`，卡数须与配方的全局 batch 一致。 |
| `eval_robotwin.sh` | RoboTwin 2.0 集群全量 10k 评测（1×8）；指定 Bucket 权重和 prepared seed cache。 |
| `eval_vqa.sh` | VQA 集群评测；指定权重和 `BENCHES`，由正式提交器冻结并执行预检。 |

```bash
CONFIG=/path/to/recipe/train.yaml RUN_NAME=my-train scripts/launch/train_cluster.sh
CONFIG=/path/to/recipe/train.yaml RUN_NAME=my-train scripts/launch/train_cluster.sh --submit
```

- `EXTRA_OVERRIDES` / `EXTRA_ARGS` 是 Bash 数组；环境覆盖时每行一个 `KEY=VALUE` 或 CLI 参数，不做 shell 展开。训练的 `MAX_STEPS` 设置配方 `num_steps`。
- H20 外部 `CONFIG` 应位于独立配方目录，依赖与配方同目录或使用 `run_recipe/` 相对路径。正式提交将冻结源码及回执保留在 `~/uflow-operations/<RUN_NAME>/`。
- 本地不启动额外 CPU rank，配方的 `data_preparation_ranks` 不得超过可见卡数。
- 5090 用 `deployment/5090/` 下的已提交配方、原生 1×8 / 4×8 混训预设（`micro_batch_size=8`、`data_preparation_ranks=32`）及 `APSW_WHEEL`；`RUN_NAME` 仅命名本地回执，集群作业名由提交器生成。
- RoboTwin 默认 prepared cache 含历史 fallback seed，不等同于原始 HWM 固定种子。按 checkpoint 的训练域设置 `--unnorm-key`。
- H20 与 RoboTwin 按工作区打包，若打包范围有未提交改动，封装会拒绝正式提交。
- VQA 的 `--preview-worktree` 仅允许预检，不能执行。预检通过不代表集群镜像、配额或运行时已经验证。
