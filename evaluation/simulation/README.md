# 仿真评测

| 位置 | 内容 |
|---|---|
| `benchmark/robotwin2.py`、`benchmark/libero.py` | 各环境独立的观察/动作适配 |
| `scripts/robotwin2.sh` | 独立仿真容器入口；`--smoke` 只执行一个动作 |
| `scripts/robotwin2_smoke.py`、`scripts/robotwin2_smoke_driver.py` | 单动作启动与真实环境验证 |
| `scripts/robotwin2_suite.py` | 固定 seeds 的多任务批跑 |
| `scripts/serve.py`、`scripts/run_robotwin.py`、`scripts/score.py` | 共用模型服务、driver 启动与计分入口 |
| `configs/robotwin2.yaml` | RoboTwin 客户端配置 |
| `protocol.py`、`metrics.py` | 共用通信协议与计分实现 |

根目录 `robotwin.py`、`run_robotwin.py` 仅保留旧导入兼容入口；新代码使用上述分类目录。

## 部署结论

**仿真是独立客户端，不装进训练环境；模型是 WebSocket server。**

```text
RoboTwin 客户端容器                         JUICE 模型服务（独立进程/机器）
SAPIEN + 机器人/物体资产 + 任务              checkpoint + 编码器 + action sampler
渲染 head RGB、产生 instruction  ────────→  predict_action
task_env.take_action(physical qpos) ←──────  反归一化的 action chunk
计算环境真实 success、记录 seed
```

同机用不同进程/容器，跨机器将 `--host` 改为模型服务 IP。server 不调用仿真；
是**仿真主动连接 server**。仿真也需要渲染 GPU，不能只准备一个 HTTP 接口。
客户端无需挂载 checkpoint、bucket 或训练数据，所有文件写在 `evaluation/.result/robotwin/`。

## HWM 依据与环境

HWM 参考目录为 `hwm-main/examples/simBenchmarks/Robotwin/eval_horizon/`：
`local/local_client.sh` 启动客户端，`common/run_client.sh` 选择 runtime/GPU，
`common/model2robotwin_interface.py` 连接模型，`common/eval_policy_cached.py` 固定 seed 并闭环评测。
模型服务在 `hwm-main/deployment/model_server/server_policy.py`。
客户端使用已有镜像 `docker.hobot.cc/imagesys/starvla-robotwin:20260806`，
runtime/资产位于镜像 `/opt/RoboTwin`，SAPIEN `3.0.0b1`，无需装进训练环境。

## 正式 benchmark 范围

- HWM 缓存中 50 任务 × `demo_clean/demo_randomized` × 每项 100 episodes = **10,000 episodes**。
- 使用相同 `--seed-offset` 固定选 seed；专家有效性检查保留。任务成功取自环境，不用 loss 代替。
- 首版仅 **ALOHA / `robotwin2_0`，14D 绝对 joint**：左六关节、左夹爪、右六关节、右夹爪。
- 仅 head RGB + 英文指令；图像预处理和反归一化由当前 checkpoint policy 执行，不照搬 HWM 图片大小。
- 正式评测不接受 ABC/Piper/Panda 或带 state 的策略；ABC 仅允许下方的单动作连通性测试。
- TCP7/8 是 base 下训练表示，不能直接当仿真的控制坐标。EEF 控制的 frame/IK/state 尚未接入此 benchmark。
- LIBERO 已有独立 7D 增量动作适配，但未接入对应 checkpoint 或做真实仿真验收，不接受 ABC 权重。

## 使用

先在**单独的推理环境**启动模型服务；明确选择可用 GPU，不自动抢占训练 GPU：

```bash
CUDA_VISIBLE_DEVICES=<模型卡> python -B -m evaluation.simulation.scripts.serve \
  --checkpoint <RoboTwin-joint且无state的checkpoint.pt> --unnorm-key robotwin2_0 \
  --weights ema --device cuda --steps 20 --host 0.0.0.0 --port 5694
```

本机检查计划，不启动 Docker/GPU、不连接 server、不写结果：

```bash
bash evaluation/simulation/scripts/robotwin2.sh --dry-run --tasks adjust_bottle --modes demo_clean --episodes 1
```

真实运行先单任务一条，再全量；`SIM_GPU` 必须显式选择空闲渲染卡：

```bash
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh \
  --host <模型服务IP> --tasks adjust_bottle --modes demo_clean --episodes 1
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh --host <模型服务IP>
```

`--execute-horizon 16` 决定多久重新预测；`--save-video` 保存回放，默认关闭。
`--task-timeout 14400` 为单任务/模式墙钟上限；正式对比固定 checkpoint、权重选择、推理步数、horizon、seed 和镜像。
模型服务用固定 `--seed` 重启后独占给一轮评测，不并发混入其他请求，以免改变 action 噪声序列。
服务不含鉴权/TLS，只在可信私网开放端口，不直接暴露公网。

## 输出与验收

每次新建结果目录：`manifest.json` 保存计划及源码/seed 哈希，`policy_metadata.json` 保存动作契约。
逐任务保留日志、`episodes.jsonl`、`summary.json`；最终 `metrics.json` 按模式汇总成功率，
`status.json` 标记完成状态。缺失/替换 seed、报错或超时不产出完整总分，不伪造逐 episode 时延。

CPU 自检：`python -B -m unittest tests.test_robotwin_benchmark`（仅标准库，不需模型/仿真/GPU）。

## 本地 40k checkpoint 的连通性

已用四卡训练的 `checkpoint_040000.pt`（ABC-130K＋VQA＋caption，EMA，Euler 20 步）
运行真实 `adjust_bottle/demo_clean`、seed `100001`：
240×320 RGB＋“Adjust the bottle.” → 返回 `[1,16,14]` 动作 → 仿真执行首个动作一次。
最终复测推理 1.045 秒、动作执行 0.450 秒，含环境初始化共 28.08 秒，客户端正常退出（exit 0）。
输入图像、动作、执行后图像与回执保存在
`evaluation/.result/robotwin/abc40k_one_action_20261109T074047Z/client_final/`。
关节运动从 `get_left/right_arm_real_jointState` 读取真实 qpos，不用 drive target 冒充状态反馈。
首轮单动作完成后曾在解释器退出时等待；现与 HWM cached driver 一样，
环境关闭、回执落盘并 flush 后退出独立客户端，避免 SAPIEN/CUDA 二次析构卡住。

此权重不是 RoboTwin 策略，只允许**跨来源单动作 smoke**，不报告任务成功率。
使用 checkpoint 自带 `abc130k` 统计反归一化，不套用 RoboTwin 统计；正式批跑仍拒绝 ABC。
测试启动方式如下（server 另起，指定该 checkpoint、`--unnorm-key abc130k --port 15794`）：

```bash
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh --smoke \
  --host 127.0.0.1 --port 15794 --unnorm-key abc130k --smoke-abc
```

加 `--dry-run` 仅检查计划；此模式不启动 Docker、GPU 或 server。
