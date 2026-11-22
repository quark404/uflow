# 模型推理服务

本目录从 checkpoint 加载模型，对外提供推理及动作结果；不运行机器人仿真器，
也不负责训练或计算 benchmark 成功率。仿真客户端在 `evaluation/simulation/`；
VQA 评测也直接复用模型推理实现。

| 文件 | 职责 |
|---|---|
| `__init__.py` | Python 包标识 |
| `policy.py` | 旧调用方使用的 `juice.model.inference` 临时导入桥 |
| `protocol.py` | NumPy/MessagePack 消息编解码、请求分发及 WebSocket 客户端 `PolicyConnection` |
| `serve.py` | WebSocket 服务命令入口，加载策略并向客户端提供推理 |
| `README.md` | 本目录职责说明 |

通用模型推理实现位于 `juice/model/inference.py`。新 RoboTwin 服务位于
`evaluation/simulation/server/`，与客户端共用本目录 `protocol.py`；其他仿真
适配器也可能使用 `serve.py`。评测入口见 [仿真手册](../../evaluation/simulation/README.md)。
