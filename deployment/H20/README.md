# H20 训练与部署

H20 与 5090 共用 `juice.training` 训练引擎。集群训练只读 bucket，
从独立源码快照启动；具体约束见 [运行规范](../../.agent/instructions/runtime.md)
和 [提交规范](../../.agent/instructions/cluster.md)。

## 目录布局

```text
deployment/H20/
├── environment/              # 本地 Conda、集群镜像和运行时依赖
│   ├── Dockerfile.h20
│   ├── constraints-h20.txt
│   ├── environment.yml
│   └── install_runtime.py
├── configs/                  # H20 配方、数据来源与历史多机提交配置
│   └── trajectory_tasks/     # 历史 1B 入口使用的 ABC 任务配置
├── submit/
│   ├── launcher.py           # RoboTwin 轨迹 / 图文混训配方及本地拉起
│   ├── submit.py             # 历史 1B 图文 + ABC 多机提交器
│   ├── mixed_h20.py          # 历史 3B 图文 + ABC 多机启动器
│   ├── environment.py        # 节点缓存与离线模型路径
│   └── job_storage.py        # 多机输出和 checkpoint 分发
├── scripts/
│   ├── run_robotwin2_local.sh # 本地 RoboTwin 训练
│   ├── robotwin2_xyz_stats.py # 训练集 XYZ 范围统计
│   ├── clean2500_lambda/     # Clean2500 图像 loss 双卡消融
│   └── clean2500_sampling/   # Clean2500 任务比例集群消融
├── optimization/             # 性能结果及按日期创建实验输出路径
└── robotwin2_cluster_test/   # 仅历史评测代码，不用于新的评测
```

ABC 全量训练配置目前仍被历史多机入口和 RoboTwin 配方构造器复用，不能作为新训练的数据默认值。
独立的旧 ABC 性能测试入口及 CPU 消融脚本已移除；本目录中的历史 1B / 3B
提交器只用于追溯，**不能直接视为当前多源训练配方**。

## 本地训练与配方

H20 测试使用 `micro=64 / accum=2`，确保固定验证和 TensorBoard 开启。
环境使用 PyTorch `2.8.0+cu128`；安装说明见 [环境准备](../../docs/install.md)。
RoboTwin 支持 `pretrain`、`posttrain`、`posttrain_clean` 及 `joint` / `eef7` / `eef8`，
state 可选择同表示或关闭。全量运行须提供 bucket 中的对应任务索引；
多源 EEF8 混训还须提供各数据源训练集 XYZ 统计。

```bash
python -m deployment.H20.submit.launcher --stage posttrain --action eef8 \
  --state same --sources robotwin2_0 --gpus 2 --run-name <新名称> \
  --output-root <可写输出目录> --task-cache-dir <bucket索引目录> \
  --eef8-xyz-stats <训练集统计文件> --prepare-only
```

去掉 `--prepare-only` 才会启动训练；本地 Docker 入口为
`deployment/H20/scripts/run_robotwin2_local.sh`，运行前须指定空闲 GPU 和依赖目录。
数据来源与归一化见 [RoboTwin 数据手册](../../data/trajectory/robotwin.md)。
图文混训缺少跨源去重索引时不保证跨库图像隔离。

## 集群与评测

`submit/submit.py` 和 `configs/submit_cfg_mixed_h20_*.json` 保留历史 ABC 多机配方，
实际启动前必须核对数据、batch、固定验证、TensorBoard、镜像和集群队列，
不能将其当作 RoboTwin 当前多源配置。新作业使用经核对的独立配方与冻结快照；
不要修改已提交作业的快照。旧环境布局的未提交快照不能复用，需重新准备。
TensorBoard 写 `/job_tboard/<run_name>/`，
`/job_data` 的持久化以平台实际设置为准。

新的 H20 和 5090 RoboTwin 自动评测统一使用
[`deployment/5090/robotwin2_cluster_test/`](../5090/robotwin2_cluster_test/README.md)；
旧 H20 评测脚本仅保留历史流程，不能用于新作业。
性能基线与有效设置见 [optimization/README.md](optimization/README.md)。
