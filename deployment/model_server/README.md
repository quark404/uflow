# 模型推理服务

本目录从 checkpoint 加载模型，对外提供推理及动作结果；不运行机器人仿真器，
也不负责训练或计算 benchmark 成功率。仿真客户端在 `evaluation/simulation/`；
VQA 评测也直接复用模型推理实现。

| 文件 | 职责 |
|---|---|
| `__init__.py` | Python 包标识 |
| `policy.py` | `CheckpointPolicy` 加载模型、编码输入、执行采样，处理动作反归一化和文本输出 |
| `protocol.py` | NumPy/MessagePack 消息编解码、请求分发及 WebSocket 客户端 `PolicyConnection` |
| `serve.py` | WebSocket 服务命令入口，加载策略并向客户端提供推理 |
| `README.md` | 本目录职责说明 |

调用关系：仿真 adapter 通过 `protocol.py` 连接 `serve.py`；服务通过 `policy.py`
执行模型推理。`deployment/5090/robotwin2_cluster_test/policy.py` 是自动评测使用的
多 worker 服务入口，复用本目录的策略和协议，并非可随意删除的重复文件。
