# H20 训练

所有配方复用 `juice.training.engine`；集群作业从独立源码快照启动，不受工作树后续修改影响。
数据和模型从 bucket 只读，运行输出写平台输出盘；操作规则见 [runtime](../../.agent/instructions/runtime.md)。

## 入口

| 入口 | 用途 |
|---|---|
| `submit_1b_multinode.py` | 约 1B、十源图文＋ABC 配方，提交 4×8 廊坊或 2×8 北京 H20 |
| `mixed_h20.py`、`configs/submit_cfg_mixed_h20_*.json` | 历史 3B 图文＋ABC 多机配方 |
| `smoke.py`、`configs/submit_cfg_smoke_*.json` | V/L 基础环境检查，不代表三模态训练通过 |
| `train_robotwin2.py`、`scripts/run_robotwin2_local.sh` | RoboTwin 轨迹训练；`--mixed-vqa` 可启用图文混训 |
| `scripts/run_local_1b_2gpu.sh`、`configs/local_1b_bucket.yaml` | 本机 1B 图文＋ABC 性能测试 |
| `robotwin2_xyz_stats.py` | RoboTwin XYZ 统计 |
| `robotwin2_cluster_test/` | 历史 H20 仿真测试；通用自动评测见 [RoboTwin 评测](../5090/robotwin2_cluster_test/README.md) |
| `optimization/` | H20 性能结论及 CPU 数据读取诊断 |

`configs/` 保存配置，`scripts/` 保存本地启动脚本。数据选择、动作表示和归一化见
[数据手册](../../data/trajectory/robotwin.md)；启用图文混训但不提供去重索引时，不保证跨库图像隔离。
RoboTwin pretrain 的 EEF8 混训需提供对应来源的训练集 XYZ 统计和轨迹任务索引。

## 环境和本机测试

H20 使用 PyTorch `2.8.0+cu128`；[安装说明](../../docs/install.md)包含本地 cuDNN/NCCL 动态库设置。
集群镜像和依赖由 `Dockerfile.h20`、`constraints-h20.txt` 和 `install_runtime.py` 管理；
训练节点使用 `--check-only`，不在线安装。需单独准备镜像未包含的 APSW 和 TensorBoard 依赖。

本地 1B 入口默认 `micro64 / accum2`、200 步、workers16/prefetch16；双卡 batch 256，
四卡 batch 512。数据准备使用 32 个 CPU rank、每 rank 16 个 I/O 线程；GPU 数由
`UFLOW_GPU_DEVICES` 指定。脚本不保存 checkpoint，短测应显式设置验证间隔：

```bash
export UFLOW_RUNTIME_SITE=/path/to/runtime-site
export UFLOW_SOURCE_DIR=/path/to/frozen/source
UFLOW_GPU_DEVICES=4,5 UFLOW_STEPS=200 \
  bash deployment/H20/scripts/run_local_1b_2gpu.sh /path/to/jfs/run validation_every=200
```

可通过 `UFLOW_WORKERS`、`UFLOW_PREFETCH`、`UFLOW_SHM_SIZE` 等覆盖；输出应使用独立 JFS 目录。
直接使用 YAML 而非脚本时，以 YAML 的 batch 和 accum 为准。性能结论见 [优化记录](optimization/README.md)。

## 集群提交和观测

`submit_1b_multinode.py` 的默认配方为 ABC＋十源图文、40k 步、每 20 步记录、
每 1000 步验证、每 5000 步保存；不是 RoboTwin 多来源配方。它会真实提交任务，
按 [集群提交规范](../../.agent/instructions/cluster.md) 检查队列、冻结配置和依赖后执行：

```bash
conda activate uflow-h20
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  python deployment/H20/submit_1b_multinode.py langfang --directory /path/to/private/new-submit-dir
```

北京 16 卡使用 `beijing`。新的多来源任务以当次冻结配方和提交回执为准，
不要将 ABC 历史测试速度或资源设置套用到新任务。排队不代表起训，需查看 rank 0 日志、
固定验证、TensorBoard 和 checkpoint；`/job_data` 是否持久化须向平台确认。
训练事件写 `/job_tboard/<run_name>/`，网页挂载仍需以平台实际结果为准。
多机性能及通信必须通过实际任务验收，单机测试不能替代。
