# uflow

视觉、语言、动作（VLA）统一 Flow Matching 训练框架，支持图文与轨迹混训、纯轨迹训练，以及独立的 VQA / 仿真评测。
Python 核心包名仍为 `juice`，目录整理不改变模型参数、动作定义与 checkpoint 格式。

## 项目结构

```text
uflow/
├── juice/                      # 核心 Python 包
│   ├── model/                  # MM-RiT 主干、冻结编码器、动作表示与采样
│   ├── dataloader/             # 图文/VQA 流式读取、多源轨迹读取、FK 转换与混采
│   ├── tasks/                  # 来源无关的任务构造与多模态模板适配
│   ├── training/               # 统一训练引擎、Loss 计算、固定验证与 Checkpoint 管理
│   ├── eval/                   # 核心评测逻辑与指标计算
│   └── utils/                  # 分布式通信、计时、日志与通用底层工具
├── deployment/                 # 各硬件平台集群镜像、提交脚本与推理服务（H20 / 5090 / model_server）
├── scripts/                    # CLI 入口（data / train / eval / inference）
├── data/                       # 数据集登记台账与来源配置（vqa / trajectory，不放 Python 代码）
├── evaluation/                 # VQA 与仿真评测基准（vqa / simulation，结果写至 evaluation/.result/）
├── tests/                      # 按子系统分类的单元测试与回归测试（model / dataloader / training 等）
├── examples/                   # 小规模任务与可视化样例（输出至 examples/.vision/）
└── docs/                       # 环境安装、架构说明、训练手册与参考资料（references/）
```

使用说明从 [文档入口](docs/README.md) 开始；模态条件与生成行为见 [架构](docs/architecture.md)，详细模块职责见 [工程布局](docs/layout.md)。

训练与平台配置统一放在 `deployment/H20/` 或 `deployment/5090/`；禁止在仓库根目录重建 `configs/`。数据和评测子模块的配置仍保留在各自目录。

## 快速开始与训练入口

一套训练引擎支持两条路线，不按数据集复制训练循环：

| 路线 | 说明 |
| :--- | :--- |
| **图文＋轨迹混训** | 图文使用 LMDB；ABC-130K 使用已发布任务索引与按需读取，来源见 [训练数据台账](data/vqa/README.md) |
| **纯轨迹训练** | RoboTwin pretrain / posttrain 支持 `joint`、`EEF7`、`EEF8`，可选同表示、同归一化的 state；见 [RoboTwin 手册](data/trajectory/robotwin.md) |

```bash
conda activate uflow-h20
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

- **训练与提交：** 完整启动参数、Global Batch 计算、验证、TensorBoard 与多机提交见 [训练手册](docs/train.md)、[H20 部署](deployment/H20/README.md) 与 [5090 部署](deployment/5090/README.md)。
- **环境配置：** 本机 H20 需按 [环境说明](docs/install.md#开发环境) 配置动态库搜索路径。
- **验证集隔离：** 启动时固定留出（轨迹按 episode、图文按图像隔离），训练中不使用留出样本。*(注：验证 loss 不等于 VQA 正确率或机器人任务成功率)*。

## 数据与评测

| 内容 | 入口 |
| :--- | :--- |
| **新数据接入、验收与迁移** | [data/README.md](data/README.md) |
| **图文来源、规模与训练选源** | [训练数据台账](data/vqa/README.md)；路径集中登记于 `data/vqa/datasets.json` |
| **JUICE Pretrain 来源与缺口** | [参考数据](data/vqa/pretrain.md) |
| **轨迹来源、动作与 State 契约** | [轨迹数据](data/trajectory/README.md) |
| **VQA / 仿真评测** | [evaluation/README.md](evaluation/README.md) |

> **存储红线：** `/horizon-bucket/` 已有对象严格只读，禁止覆盖、改名或删除；下载与转换先写个人 JFS，经授权发布时仅创建独立新版本。训练任务使用独立源码快照，不修改历史输出或激活中的快照。

## 开发与协作规范

```bash
make test
make test-data
make test-training
```

- **代码与测试：** 测试规范见 [测试说明](tests/README.md)。新增代码需归入对应子模块，禁止向仓库根目录、`data/` 或 `tests/` 根目录堆放临时脚本。
- **文档与分析：** 环境安装见 [环境说明](docs/install.md)，路线图见 [待办](docs/roadmap.md)，读取逻辑见 [加载](docs/loading.md)，项目排期见 [timeline.md](timeline.md)。分析报告与图表存放于 Git 忽略的 `docs/.report/`。
- **AI Agent 接管与规范：** 所有 AI 编程助手进入仓库必须先阅读 [AGENTS.md](AGENTS.md)，并按需加载 `.agent/instructions/` 下的专项 SOP 与 `.codex/skills/` 诊断工具。

## 许可与参考

见 [LICENSE](LICENSE)。论文与来源记录在 [参考资料](docs/references/juice/README.md)。
