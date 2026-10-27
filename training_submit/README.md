# 集群 smoke

**训练只在集群执行；本地 `conda juice` 仅用于提交工具和静态检查。** 当前使用 `submit_cfg_smoke_small_8gpu_5090.json`，默认 `execute=false`，只预览、不申请资源。正式 base 和原 4/8 卡配置不变；提交命令和历次记录见 `submission_log.md`。

**已跑通**：2026-10-26，任务 `aidc01-3fd55865d784`，8×RTX 5090，20 步训练＋2 步恢复，`Succeeded` / `PASS`。仅验证小主干流程，不代表正式 base 训练完成。

**提交安全**：仓库模板不保存 `job_password`。正式提交时，在被 Git 忽略的 `outputs/` 快照或 `training_submit/*.local.json` 中单独设置密码；不要依赖 SDK 默认密码，也不要将 Token 或真实密码写入文档。

## 这次跑什么

- 单节点 8 卡：提交 JSON 中 `num_workers=1`、`gpu_per_worker=8`。
- 配置：`configs/base/base_vl_smoke_small_8gpu.yaml`；小主干从零初始化（宽度 768、8 层、12 头、每头 64），冻结原 SigLIP2/T5，不启用 Action。
- 原路径读取 ALLaVA 的 10000 条内存采样；不复制图片、标注或模型。
- 全局 batch 为 `4 × 1 × 8 = 32`，每个 micro-batch 覆盖 joint / t2i / i2t；只缩小 JUICE 主干，不改数据或 encoder。
- 训练 20 步，保存后恢复 2 步；两阶段复用同一 NCCL 进程组，避免重复初始化。检查有限 loss/梯度、三种目标、两个 checkpoint。
- 输出及模型缓存在 `/job_data/juice_smoke`；进程通信临时目录用短路径 `/tmp`，避免 Unix socket 路径超长。均不写 bucket；成功标志是运行目录内 `smoke_result.json` 的 `PASS`。

原全量主干在 5090 上因显存预检失败（空闲 30.87 GiB，下限 46.99 GiB）。小主干按实际参数重新计算下限，**不绕过显存保护**；其成功仅代表流程跑通，不代表正式大模型可在 5090 上训练。

## 提交前必须确认

1. **资源与显存**：项目 `horizon-labs`，队列 `project-5090-horizon-labs-aidc`，平台返回集群为 `hcloud`。保留 DDP、Adam 和两份 EMA；8 卡不会合并显存。缩小主干必须显式选择 `--profile small`。
2. **提交工具**：已核对 `juice` 中的 RoboOrchard 提交器，支持 `torchrun` 并按资源数生成启动参数；`wall_time=60` 表示 60 分钟。上传项会以末级名称放到远端根目录，草案上传完整代码目录，并在启动前将登记表移动至 `data/dataset_info.json`，不涉及原始数据。
3. **输入/输出**：已核对 SDK 将两个输入 bucket 设为 `READ_ONLY`；`output_bucket=null` 不声明输出 bucket。`/job_data` 的可用容量由入口检查，任务后保留方式仍待确认。实际提交快照设置 `env.JUICE_CLUSTER_IO_CONFIRMED="1"`，预览模板仍为 `"0"`。
4. **镜像**：小主干模板运行 `install_runtime.py`，直接读取 `pyproject.toml` 安装运行依赖和 `[train]`，通过 `PYTHONPATH` 使用上传源码，不再打包安装 JUICE。新增依赖放在集群任务代码目录的 `.python_user`，显式加入 Python 搜索路径；仅在集群安装，不修改本地环境，不下载模型。

## 集群启动入口

平台应生成等价命令，**只在已分配的集群节点运行**（`WORKING_PATH` 为上传后的仓库根目录）：

```bash
cd "$WORKING_PATH"
torchrun --standalone --nnodes=1 --nproc-per-node=8 training_submit/smoke.py --world-size 8 --profile small
```

平台若已启动 8 个 rank，不要在每个 rank 内再次执行 `torchrun`。重复实验使用不同 `--run-name`，已有输出不会覆盖。这里只验证流程，不判断收敛；廊坊 H20 的 4 卡任务保留排队，不重复提交，长训暂不启动。
