# 部署目录

本目录负责平台训练启动适配和模型推理服务；统一锁版提卡入口位于 `scripts/launch/`，训练循环共用 `juice/training/`，评测任务位于 `evaluation/`，数据登记位于 `data/`。

| 目录 | 职责 | 说明 |
| :--- | :--- | :--- |
| `H20/` | H20 环境、基线配置与集群提交适配 | [H20 说明](H20/README.md) |
| `5090/` | 5090 基线配置、提交适配与本地烟雾脚本 | [5090 说明](5090/README.md) |
| `model_server/` | 加载 checkpoint，提供通用模型推理和客户端通信（不含仿真环境） | [模型服务说明](model_server/README.md) |

RoboTwin 仿真评测入口及协议见 [仿真手册](../evaluation/simulation/README.md)。`H20/submit/launcher.py` 的混训分支复用部分 5090 配置；严禁修改在途任务的冻结源码快照。