# 部署目录

本目录负责平台训练启动和模型推理服务；训练循环仍共用 `juice/training/`，
评测任务和指标位于 `evaluation/`，数据登记位于 `data/`。

| 目录 | 职责 | 逐文件说明 |
|---|---|---|
| `H20/` | H20 环境、训练配方、本地/集群启动及性能诊断 | [运行及目录说明](H20/README.md) |
| `5090/` | 5090 训练配置与提交、性能诊断 | [运行及目录说明](5090/README.md) |
| `model_server/` | 加载 checkpoint，提供通用模型推理和客户端通信；不实现仿真环境 | [模型服务结构](model_server/README.md) |
| `__init__.py` | 将 `deployment` 声明为 Python 包 | — |

RoboTwin 仿真评测入口及协议见 [仿真手册](../evaluation/simulation/README.md)。
`H20/submit/launcher.py` 的混训分支读取部分 5090 配置；不要改动在途任务的冻结源码。
