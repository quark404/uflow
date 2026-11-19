# CLI 入口脚本规范（`scripts/`）

`scripts/` 存放整个项目可复用的命令行（CLI）入口脚本，作为外部调度与内部核心库 `juice/` 之间的**薄封装层（Thin Wrapper）**。

## 1. 目录结构

```text
scripts/
├── data/          # 数据下载、LMDB 转换、去重/任务索引构建与离线验收检查
├── train/         # 统一训练入口（scripts.train.train → juice.training.engine.train）
├── eval/          # 独立模型导出评估与兼容计分辅助脚本（主评测基准见 evaluation/）
└── inference/     # 离线单样本/批量推理与可视化预测入口
```

## 2. 开发与边界纪律（参考 `.agent/instructions/engineering.md`）

- **薄脚本原则（Thin CLI）：** 脚本只负责命令行参数解析、配置加载与边界一次性校验；所有核心算法、数据解析、模型前向与训练循环必须沉淀在 `juice/` 对应子包中，严禁把核心业务逻辑写死在脚本里。
- **硬件解耦：** `scripts/` 保持平台无关，**严禁**在此硬编码特定集群（H20 / 5090）的 GPU 拓扑、挂载路径或镜像配置（硬件与提交逻辑统一归入 `deployment/`）。
- **禁止堆放临时脚本：** 调试或一次性实验脚本严禁留在 `scripts/` 或仓库根目录。