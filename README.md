# uflow

视觉、语言、动作（VLA）统一 Flow Matching 训练框架，支持图文与轨迹混训、纯轨迹训练，以及独立的 VQA / 仿真评测。
Python 核心包名为 `juice`；目录整理不改变模型参数、动作定义与 checkpoint 格式。

## 文档导航

| 我想… | 从这里开始 |
| :--- | :--- |
| 配置环境 | [环境说明](docs/install.md) |
| 理解模型与模态条件 | [架构](docs/architecture.md)、[Loss](docs/loss.md)、[动作表示](docs/actions.md) |
| 启动训练 | [训练手册](docs/train.md)、[H20 部署](deployment/H20/README.md)、[5090 部署](deployment/5090/README.md) |
| 接入或查询数据 | [标准接入流程](docs/data-onboarding.md)、[数据总览](data/README.md)、[图文数据](data/vqa/README.md)、[轨迹数据](data/trajectory/README.md) |
| 查看大规模训练配方版本 | [训练数据版本](data/readiness.md) |
| 跑评测 | [evaluation/README.md](evaluation/README.md) |
| 找代码放哪里 | [工程布局](docs/layout.md)、[数据读取](docs/loading.md) |
| 写测试 | [测试说明](tests/README.md) |
| 作为 AI Agent 接手 | [AGENTS.md](AGENTS.md) → [.agent/README.md](.agent/README.md) |

完整文档索引见 [docs/README.md](docs/README.md)。

## 项目结构

```text
uflow/
├── juice/              # 核心 Python 包
│   ├── model/          #   MM-RiT 主干、冻结编码器、动作表示与采样
│   ├── dataloader/     #   图文/VQA 流式读取、多源轨迹读取、FK 转换与混采
│   ├── tasks/          #   来源无关的任务构造与多模态模板
│   ├── training/       #   唯一训练引擎、Loss、固定验证与 Checkpoint
│   ├── eval/           #   核心评测逻辑与指标
│   └── utils/          #   分布式、计时、日志等底层工具
├── scripts/            # CLI 入口（data / train / inference / eval）
├── deployment/         # 训练与平台配置、镜像、提交脚本（H20 / 5090）与推理服务（model_server）
├── data/               # 数据集登记、来源配置与台账（vqa / trajectory，不放 Python 代码）
├── evaluation/         # VQA 与仿真 benchmark（结果写至 evaluation/.result/）
├── tests/              # 按子系统分类的单元与回归测试
├── examples/           # 小规模任务与可视化样例（输出至 examples/.vision/）
├── docs/               # 安装、架构、训练手册与参考资料
├── .agent/             # AI Agent 专项 SOP（入口为 AGENTS.md）
└── .codex/skills/      # 诊断技能：debug / tensorboard / results-analysis
```

训练与平台配置统一放在 `deployment/H20/` 或 `deployment/5090/`，**禁止**在仓库根目录重建 `configs/`；数据与评测子模块的配置保留在各自目录。

## 快速开始

一套训练引擎支持两条路线，不按数据集复制训练循环：

| 路线 | 说明 |
| :--- | :--- |
| **图文＋轨迹混训** | 图文使用 LMDB 流式读取；多源轨迹（数十个机器人来源）使用各自已发布的离线任务索引按需读取。来源见 [图文数据](data/vqa/README.md) 与 [轨迹数据](data/trajectory/README.md) |
| **纯轨迹训练** | 任意已登记的轨迹来源组合（pretrain / posttrain），支持 `joint`、`EEF7`、`EEF8`，可选同表示、同归一化的 state；选源以训练配方为准，示例见 [RoboTwin 手册](data/trajectory/robotwin.md) |

```bash
conda activate uflow-h20
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2 \
  --set batch_size=256 micro_batch_size=64 grad_accum_steps=2 trajectory_checkpoint_every=0
```

- **Global Batch：** `GPUs × micro × accumulation`。按 [H20 基线](deployment/H20/README.md)，`micro=64 / accum=2` 且关闭轨迹激活重计算；5090 基线独立维护。
- **可观测性：** 每次训练（含 smoke test）必须开启 TensorBoard 与固定留出验证（默认每 1,000 步）。留出集在启动时固定（轨迹按 episode、图文按图像隔离），不参与训练。*验证 loss 不等于 VQA 正确率或机器人任务成功率。*
- **本机 H20：** 需按 [环境说明](docs/install.md#开发环境) 配置动态库搜索路径。

## 测试

```bash
make test             # 全量（CPU、离线，不访问 bucket、不提交集群）
make test-data        # dataloader
make test-training    # training
make test-evaluation  # evaluation
```

新增代码归入对应子模块；禁止在仓库根目录、`data/` 或 `tests/` 根目录堆放临时脚本。

## 存储与协作红线

- **临时目录规范**：严禁直接在 `/tmp/` 根目录下创建临时脚本、日志、测试数据或中间产物；所有临时文件与测试目录必须统一放在 `/tmp/yaoting.huang-labs/` 下（例如 `/tmp/yaoting.huang-labs/uflow/...`），并在验收完成后及时清理。
- **Bucket 只读：** `/horizon-bucket/` 已有对象禁止覆盖、改名或删除；下载与转换先写个人 JFS，经授权发布时只创建独立新版本。
- **快照隔离：** 集群训练从 `~/uflow-operations/` 下的独立源码快照启动，不修改历史输出或运行中的快照。
- **Git 卫生：** 数据集、checkpoint、TensorBoard 事件与 trace 不进 Git；分析报告写入 Git 忽略的 `docs/.report/`。
- **授权：** 提交/取消集群任务、发布 bucket、修改训练配方、安装依赖、删除 checkpoint 均需明确授权。完整规则见 [AGENTS.md](AGENTS.md)。

## 许可与参考

见 [LICENSE](LICENSE)。论文与来源记录见 [参考资料](docs/references/juice/README.md)，路线图见 [待办](docs/roadmap.md)。
