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
│   ├── submit.py             # 外部配方预检与多机提交；兼容历史 1B 入口
│   ├── mixed_h20.py          # 历史 3B 图文 + ABC 多机启动器
│   ├── environment.py        # 节点缓存与离线模型路径
│   └── job_storage.py        # 多机输出和 checkpoint 分发
├── scripts/
│   ├── run_robotwin2_local.sh # 本地 RoboTwin 训练
│   ├── robotwin2_xyz_stats.py # 训练集 XYZ 范围统计
│   ├── clean2500_lambda/     # Clean2500 图像 loss 双卡消融
│   ├── clean2500_sampling/   # Clean2500 任务比例集群消融
│   ├── clean2500_architecture/ # Clean2500 模型入口消融
│   ├── clean2500_flow/       # Clean2500 flow 配方消融
│   ├── pretrain_transfer/    # 预训练到后训练迁移实验说明
│   └── vqav2_posttrain/      # VQAv2 后训练配方与提交
├── optimization/             # 性能结果及按日期创建实验输出路径
└── _archive_/                # 历史评测代码；新链路完整验收前保留，不参与测试收集
```

ABC 全量训练配置目前仍被历史多机入口和 RoboTwin 配方构造器复用，不能作为新训练的数据默认值。
独立的旧 ABC 性能测试入口及 CPU 消融脚本已移除；本目录中的历史 1B / 3B
旧调用只用于追溯，**不能直接视为当前多源训练配方**。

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

`submit/submit.py` 支持独立配方及原训练源码的副本；传入 `--config` 时只使用指定配方，
不回退到历史 ABC 配置。`--source-root` 指向要打包的源码树，配方所在目录中的
相关文件会复制到快照的 `run_recipe/`。旧调用仍保留历史行为，不能视为当前多源配方。
外部配方可用 `--nodes` 指定节点数（每节点 8 卡）；不指定时廊坊为 4 节点、北京为 2 节点。
节点数必须与外部配方的 batch、micro batch 和梯度累积配置一致。

```bash
python -m deployment.H20.submit.submit langfang \
  --directory ~/uflow-operations/<新预检目录> \
  --source-root ~/uflow-operations/<原训练源码>/source \
  --config ~/uflow-operations/<原训练源码>/source/run_recipe/train.yaml --dry-run
```

预检复制快照，使用快照的训练入口执行配置预检，并打印及保存 `submission_spec.json`：
其中包含远端命令、实际配方、数据源、索引、固定验证及资源信息。预检不调用 AIDI SDK，
只核对本地上传目录布局；不代表 SDK 打包、镜像启动或实际训练已经验证。获得明确提交
授权后，使用相同参数将 `--dry-run` 替换为 `--reuse-prepared`；已提交快照不可修改。
实际启动前仍须核对数据、batch、固定验证、TensorBoard、镜像和队列。
TensorBoard 写 `/job_tboard/<run_name>/`，
`/job_data` 的持久化以平台实际设置为准。

H20 和 5090 RoboTwin 评测入口与验收状态见 [仿真手册](../../evaluation/simulation/README.md)；
旧 H20 脚本已归档。
性能基线与有效设置见 [optimization/README.md](optimization/README.md)。
